"""12.5 detector pipeline: cleaning, background, hysteresis, components, classes, persistence, reasons."""

from pathlib import Path

import numpy as np
import pytest

from thermalanomaly.sim.scenes import Fire, SceneConfig, simulate_sequence, world_to_pixel
from thermalanomaly.thermal.artefacts import ArtefactModel
from thermalanomaly.thermal.background import (
    _nanmedian_quiet,
    clean_frame,
    grid_background,
    median_background,
    robust_sigma,
)
from thermalanomaly.thermal.components import hysteresis_mask, label, regionprops
from thermalanomaly.thermal.detect import DEFAULT_CONFIG, Detector, DetectorConfig, detect
from thermalanomaly.thermal.geometry import subpage_mask

ROOT = Path(__file__).resolve().parents[1]


def flat(t=30.0, noise=0.2, seed=0):
    return t + np.random.default_rng(seed).normal(0, noise, (24, 32))


def test_config_file_matches_defaults():
    assert DetectorConfig.from_yaml(ROOT / "config" / "detector.yaml").to_dict() == DEFAULT_CONFIG
    with pytest.raises(ValueError):
        DetectorConfig.from_dict({"no_such_key": 1})


def test_nanmedian_by_sort_equals_numpy():
    from numpy.lib.stride_tricks import sliding_window_view

    rng = np.random.default_rng(3)
    for _ in range(20):
        a = rng.normal(size=(24, 32))
        a[rng.random(a.shape) < 0.3] = np.nan
        w = sliding_window_view(np.pad(a, 4, constant_values=np.nan), (9, 9))
        with np.errstate(all="ignore"), pytest.warns(RuntimeWarning) if np.isnan(w).all(axis=(2, 3)).any() \
                else _null():
            ref = np.nanmedian(w, axis=(2, 3))
        assert np.allclose(_nanmedian_quiet(w, (2, 3)), ref, equal_nan=True)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_clean_frame_interpolates_dead_pixels():
    f = flat()
    f[5, 5] = np.nan
    f[6, 7] = -40.0           # stuck at the floor
    f[0, 0] = 400.0           # out of range
    g, bad = clean_frame(f)
    assert bad.sum() == 3 and np.isfinite(g).all() and abs(g[5, 5] - 30) < 1


def test_median_background_ignores_excluded_hot_pixels():
    f = flat(noise=0)
    f[10:13, 10:13] = 80
    ex = f > 50
    assert np.allclose(median_background(f, 9, exclude=ex)[11, 11], 30)
    assert robust_sigma(flat(noise=0.5) - 30) == pytest.approx(0.5, rel=0.15)


def test_grid_background_on_a_gradient():
    yy, xx = np.mgrid[:24, :32]
    f = 20 + 0.1 * xx + 0.05 * yy
    bg, sd = grid_background(f, np.ones_like(f, bool))
    assert np.abs(bg - f)[4:-4, 4:-4].max() < 0.3


def test_components_and_hysteresis():
    m = np.zeros((24, 32), bool)
    m[2, 2] = m[3, 3] = True             # diagonal: one component with 8-connectivity, two with 4
    m[10, 10:14] = True
    assert label(m, 2)[1] == 2 and label(m, 1)[1] == 3
    assert label(m, 2, min_size=3)[1] == 1
    lab, _ = label(m, 2)
    props = regionprops(lab)
    assert [p.area for p in props] == [2, 4] and props[1].centroid == (10.0, 11.5)
    assert props[1].compactness < props[0].compactness or props[0].compactness < 1
    low = np.zeros((5, 5), bool)
    low[1, 1:4] = True
    low[3, 3] = True
    high = np.zeros((5, 5), bool)
    high[1, 2] = True
    assert hysteresis_mask(low, high).sum() == 3


def test_single_hotspot_detected_with_reason_and_area():
    f = flat(seed=1)
    f[8:10, 20:22] += 25
    r = detect(f)
    assert len(r.regions) == 1
    g = r.regions[0]
    assert g.cls == "burning_hotspot" and not g.alarm                # one frame: candidate, not alarm
    assert g.area_px == 4 and g.area_m2 == pytest.approx(4 * 1.3014 * 1.0510, rel=0.01)
    assert g.reason.startswith("excess ") and "4 px" in g.reason and "persists 1 frame" in g.reason
    assert 8 <= g.centroid_rc[0] <= 9 and 20 <= g.centroid_rc[1] <= 21
    assert g.score > 20


def test_warm_dry_vs_burning_vs_normal():
    f = flat(seed=2, noise=0.1)
    f[3:5, 3:5] += 5          # warm/dry stubble patch
    f[15:17, 25:27] += 30     # burning
    cls = sorted(r.cls for r in detect(f).regions)
    assert cls == ["burning_hotspot", "warm_dry"]
    assert detect(flat(seed=3)).regions == []                        # nothing on a featureless field


def test_persistence_makes_an_alarm_and_glint_does_not():
    d = Detector({"persist_frames": 2})
    for k in range(3):
        f = flat(seed=10 + k)
        f[8:10, 8:10] += 30                                          # a persistent fire
        if k == 1:
            f[18, 25] += 100                                         # a one-frame glint
        r = d.process(f, float(k))
    alarms = r.alarms
    assert len(alarms) == 1 and alarms[0].persistence == 3 and "persists 3 frames" in alarms[0].reason
    d2 = Detector()
    f = flat(seed=20)
    f[18, 25:27] += 100
    assert d2.process(f, 0).alarms == []
    assert d2.process(flat(seed=21), 1).alarms == []


def test_stuck_pixels_detected_over_time():
    d = Detector({"stuck_frames": 3})
    for k in range(4):
        f = flat(seed=30 + k)
        f[4, 4] = 77.0                                               # identical value every frame
        r = d.process(f, k)
    assert r.bad_pixels[4, 4] and not any(rg.cls == "burning_hotspot" for rg in r.regions)


def test_chess_offset_corrected_and_stale_subpage_degrades():
    f = flat(seed=4, noise=0.1) + np.where(subpage_mask(), 0.8, 0.0)
    r = detect(f)
    assert r.chess_offset_c == pytest.approx(0.8, abs=0.1) and r.quality == "OK" and r.regions == []
    g = flat(seed=5, noise=0.1) + np.where(subpage_mask(), 4.0, 0.0)
    g[10:12, 10:12] += 30
    rg = detect(g, {"persist_frames": 1})
    assert rg.quality.startswith("DEGRADED") and rg.alarms == []


def test_emissivity_correction_raises_temperatures():
    f = flat(noise=0)
    d = Detector({"emissivity": 0.95})
    g, _ = d.calibrate(f)
    assert (g > f).all()


@pytest.mark.parametrize("mode,bg", [("robust", "median"), ("fixed", "median"), ("auto", "median"),
                                     ("robust", "grid")])
def test_modes_find_a_simulated_fire(mode, bg):
    cfg = SceneConfig(seed=11, fires=[Fire(4.0, -2.0, 1.0, 500)], hour=10)
    rec, _, _ = simulate_sequence(cfg, 2)
    d = Detector({"threshold_mode": mode, "background": bg})
    r = [d.process(f, t) for f, t in zip(rec.frames, rec.t)][-1]
    rr, cc = world_to_pixel(4.0, -2.0, 40)
    hits = [g for g in r.regions if abs(g.centroid_rc[0] - rr) < 2 and abs(g.centroid_rc[1] - cc) < 2]
    assert hits and hits[0].cls == "burning_hotspot" and hits[0].alarm


def test_no_alarms_on_fire_free_noon_scene_with_roofs():
    cfg = SceneConfig(seed=12, n_roofs=3, hour=13, artefacts=ArtefactModel(netd_k=0.2, n_dead=4, seed=1))
    rec, _, _ = simulate_sequence(cfg, 5)
    d = Detector()
    assert sum(len(d.process(f, t).alarms) for f, t in zip(rec.frames, rec.t)) == 0


def test_result_summary_is_json_ready():
    import json

    f = flat()
    f[5:7, 5:7] += 20
    s = detect(f).summary()
    json.dumps(s)
    assert s["n_regions"] == 1 and s["latency_ms"] >= 0


def test_over_range_fire_core_is_part_of_the_region_not_a_dead_pixel():
    """DEFECT-FIX: the twin (and the real driver) report > 300 C for a hot core; those pixels must stay in the
    burning region (clipped to the cap, area flagged as a lower bound), not be removed as dead pixels (a hole)."""
    f = 30 + np.random.default_rng(5).normal(0, 0.2, (24, 32))
    f[10:15, 10:15] = 200.0
    f[11:14, 11:14] = 315.0
    r = Detector().process(f, 0.0)
    assert not r.bad_pixels[11:14, 11:14].any()
    assert (r.class_map[10:15, 10:15] == 2).all()
    assert len(r.regions) == 1 and r.regions[0].area_px == 25 and r.regions[0].area_lower_bound
    g = f.copy()
    g[2, 2] = 5000.0                                   # an absurd value (bus error) is still a bad pixel
    assert Detector().process(g, 0.0).bad_pixels[2, 2]


def test_stale_subpage_detected_on_the_first_stale_frame():
    """DEFECT-FIX (fault rehearsal, satsim thermal_subpage_loss): a subpage whose 384 pixels repeat the previous
    frame bit-for-bit is stale: the frame is DEGRADED at once (no alarm) and the stale half is interpolated from the
    fresh half; the chess-offset rule alone missed it on a hovering scene (offset < 1.5 C)."""
    rng = np.random.default_rng(3)
    m = subpage_mask(24, 32)
    det = Detector()
    f0 = 30 + rng.normal(0, 0.2, (24, 32))
    det.process(f0, 0.0)
    f1 = 30 + rng.normal(0, 0.2, (24, 32))
    f1[m] = f0[m]                                      # subpage pixels not refreshed
    r = det.process(f1, 1.0)
    assert r.quality.startswith("DEGRADED") and "stale" in r.quality
    assert r.bad_pixels[m].all() and not r.bad_pixels[~m].any()
    f2 = 30 + rng.normal(0, 0.2, (24, 32))
    assert det.process(f2, 2.0).quality == "OK"         # recovers on the next fresh frame
