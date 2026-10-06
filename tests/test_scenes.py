"""12.4 scene and frame simulator."""

import numpy as np
import pytest

from thermalanomaly.sim.scenes import (
    Fire,
    SceneConfig,
    make_scene,
    random_fire,
    simulate_sequence,
    sun_factor,
    world_to_pixel,
)
from thermalanomaly.sim.twin_scenes import twin_dataset_scene
from thermalanomaly.thermal.artefacts import ArtefactModel

QUIET = ArtefactModel(netd_k=0, chess_sigma_c=0, row_sigma_c=0, col_sigma_c=0, vignetting_k=0)


def test_deterministic_by_seed():
    cfg = SceneConfig(seed=5, fires=[Fire(3, 2, 1.0, 500)], n_roofs=1, glint_prob=0.5)
    a, _, _ = simulate_sequence(cfg, 3)
    b, _, _ = simulate_sequence(cfg, 3)
    assert np.array_equal(a.frames, b.frames, equal_nan=True)
    c, _, _ = simulate_sequence(cfg.with_(seed=6), 3)
    assert not np.allclose(a.frames, c.frames, equal_nan=True)


def test_labels_and_shapes():
    rec, infos, _ = simulate_sequence(SceneConfig(seed=1), 4)
    assert rec.source == "SIMULATED" and "SIMULATED" in rec.meta["label"]
    assert rec.frames.shape == (4, 24, 32) and rec.truth_fire_fraction.shape == (4, 24, 32)
    assert np.allclose(np.diff(rec.t), 1.0)                       # 2 Hz subpages -> 1 s full frames
    assert rec.truth_fire_fraction.sum() == 0


def test_fire_location_and_fraction_conserve_area():
    cfg = SceneConfig(seed=2, fires=[Fire(4.0, -3.0, 1.5, 500)], artefacts=QUIET, psf_sigma_px=0)
    rec, _, scene = simulate_sequence(cfg, 1)
    ff = rec.truth_fire_fraction[0]
    px_area = scene.px_m[0] * scene.px_m[1]
    assert ff.sum() * px_area == pytest.approx(np.pi * 1.5**2, rel=0.05)
    r, c = world_to_pixel(4.0, -3.0, 40)
    rr, cc = np.unravel_index(ff.argmax(), ff.shape)
    assert abs(rr - r) <= 1 and abs(cc - c) <= 1
    assert rec.frames[0][rr, cc] > np.nanmedian(rec.frames[0]) + 50


def test_onset_and_flicker():
    cfg = SceneConfig(seed=3, fires=[Fire(0.2, 0.1, 0.3, 400, onset_s=2.5, flicker_frac=0.1)], artefacts=QUIET)
    rec, _, _ = simulate_sequence(cfg, 6)
    ff = rec.truth_fire_fraction.sum(axis=(1, 2))
    assert ff[0] == 0 and ff[1] == 0 and ff[4] > 0
    peak = rec.frames[3:].max(axis=(1, 2))
    assert np.ptp(peak) > 0.5                                   # flicker changes the hot pixel frame to frame


def test_time_of_day_and_false_sources():
    assert sun_factor(12) == pytest.approx(1) and sun_factor(3) == 0
    noon = make_scene(SceneConfig(seed=4, hour=12))
    night = make_scene(SceneConfig(seed=4, hour=22))
    assert noon.temp_c.std() > night.temp_c.std()              # sun spreads the class temperatures
    s = make_scene(SceneConfig(seed=4, n_roofs=3))
    assert len(s.roofs) == 3 and (s.cls == 5).any()
    rec, infos, _ = simulate_sequence(SceneConfig(seed=4, glint_prob=1.0, artefacts=QUIET), 2)
    assert all(i["glint"] is not None for i in infos)
    assert rec.frames.max() > 45 and rec.truth_fire_fraction.sum() == 0   # glint is hot but is not fire


def test_motion_makes_chess_artefact():
    fire = [Fire(0, 0, 2.0, 500)]
    still, _, _ = simulate_sequence(SceneConfig(seed=7, fires=fire, artefacts=QUIET), 1)
    moving, _, _ = simulate_sequence(SceneConfig(seed=7, fires=fire, artefacts=QUIET, velocity_mps=(3.0, 0)), 1)
    d = np.abs(moving.frames[0] - still.frames[0])
    assert d.max() > 5                                          # subpage 1 sees the fire displaced by 1.5 m


def test_band_mode_runs_and_is_cooler_for_small_fire():
    f = [Fire(0.3, 0.2, 0.3, 700)]
    sb, _, _ = simulate_sequence(SceneConfig(seed=8, fires=f, artefacts=QUIET), 1)
    bd, _, _ = simulate_sequence(SceneConfig(seed=8, fires=f, artefacts=QUIET, mode="band"), 1)
    assert sb.frames[0].max() > bd.frames[0].max()


def test_random_fire_inside_frame():
    rng = np.random.default_rng(0)
    for _ in range(20):
        f = random_fire(rng, 40, 2.0, 500)
        r, c = world_to_pixel(f.x_m, f.y_m, 40)
        assert 3 <= r <= 20 and 3 <= c <= 28


def test_twin_scene_from_golden_dataset():
    rec, truth = twin_dataset_scene()
    assert rec.source == "TWIN" and rec.frames.shape == (20, 24, 32)
    assert truth["fire_fraction"].shape == (20, 24, 32) and truth["fire_fraction"].max() > 0.5
    hot = rec.frames[0][truth["fire_fraction"][0] > 0.5]
    assert hot.mean() > np.median(rec.frames[0]) + 20          # the twin's fire is where its truth says
