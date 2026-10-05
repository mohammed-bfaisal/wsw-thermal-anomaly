"""12.2 sensor model, footprint and artefacts."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from thermalanomaly.thermal.artefacts import ArtefactModel, combine_subpages
from thermalanomaly.thermal.geometry import (
    REFRESH_RATES_HZ,
    SensorModel,
    frame_footprint_m,
    min_area_for_full_pixels,
    min_full_pixels,
    netd_at_rate,
    pixel_footprints_m,
    pixel_size_nadir_m,
    pixels_for_area,
    subpage_mask,
)

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden_e12"


@pytest.mark.parametrize("alt,axis,pdf", [(40, 0, 1.3), (50, 0, 1.6), (50, 1, 1.3)])
def test_footprint_matches_pdf_within_5_percent(alt, axis, pdf):
    g = pixel_size_nadir_m(alt)[axis]
    assert abs(g - pdf) / pdf <= 0.05, g


def test_footprint_40m_along_track_pdf_value_is_approximate():
    """PDF says 1.0 m; exact pinhole geometry gives 1.051 m (5.1 % above), which is satsim's documented 1.05 m.

    Recorded in docs/ATTEMPT_LOG.md (12.2) and docs/PLAN_ADAPTATIONS.md; the tolerance is not loosened.
    """
    gy = pixel_size_nadir_m(40)[1]
    assert gy == pytest.approx(1.05, rel=0.01)
    assert 0.05 < (gy - 1.0) / 1.0 < 0.06


def test_footprint_matches_satsim_value_at_40m():
    gx, gy = pixel_size_nadir_m(40)                 # satsim documents 1.30 x 1.05 m at 40 m
    assert gx == pytest.approx(1.30, abs=0.01) and gy == pytest.approx(1.05, abs=0.01)


def test_footprint_cross_check_against_golden_twin_truth():
    """satsim truth.json gives the frame footprint on the ground for each thermal frame (TWIN, hover at 40 m)."""
    truth = json.loads((GOLDEN / "truth.json").read_text())
    fp = truth["thermal_frames"][0]["footprint_m"]
    spans = sorted([fp["x_max"] - fp["x_min"], fp["y_max"] - fp["y_min"]])
    ours = sorted(frame_footprint_m(truth["thermal_frames"][0]["alt_m"]))
    for a, b in zip(spans, ours):
        assert abs(a - b) / b <= 0.05, (spans, ours)   # jitter of 0.5 deg moves the edges slightly


def test_per_pixel_footprint_nadir_and_tilt():
    wx, wy = pixel_footprints_m(40)
    gx, gy = pixel_size_nadir_m(40)
    assert wx.shape == (24, 32) and wy.shape == (24, 32)
    assert wx.mean() == pytest.approx(gx, rel=0.02)
    assert wy.mean() == pytest.approx(gy, rel=0.06)
    assert wx[:, 16].min() < wx[:, 0].max()            # edge pixels are larger than centre ones
    wxt, wyt = pixel_footprints_m(40, pitch_deg=20)
    assert wyt.mean() > wy.mean() and wxt.mean() > wx.mean()   # looking off nadir enlarges the footprint


def test_wide_variant():
    s = SensorModel.variant("BAA")
    assert (s.fov_x_deg, s.fov_y_deg) == (110, 75)
    assert pixel_size_nadir_m(40, s)[0] > 3.0


def test_refresh_rates_and_noise():
    assert REFRESH_RATES_HZ == (0.5, 1, 2, 4, 8, 16, 32, 64)
    assert netd_at_rate(0.1, 1) == pytest.approx(0.1)
    assert netd_at_rate(0.1, 4) == pytest.approx(0.2)
    assert SensorModel(refresh_hz=2).frame_period_s == pytest.approx(1.0)
    with pytest.raises(ValueError):
        netd_at_rate(0.1, 3)


def test_minimum_pixels_for_area():
    a_px = math.prod(pixel_size_nadir_m(40))
    assert pixels_for_area(a_px * 4, 40) == pytest.approx(4)
    assert min_full_pixels(a_px, 40) == 0                       # one pixel's area may straddle 4 pixels
    # a SQUARE of 9 pixel areas is 2.70 x 3.34 pixels (pixels are 1.30 x 1.05 m) -> 1 x 2 whole pixels at worst
    assert min_full_pixels(a_px * 9, 40) == 2
    a = min_area_for_full_pixels(4, 40)
    assert min_full_pixels(a, 40) >= 4
    assert min_full_pixels(a * 0.8, 40) < 4


def test_subpage_masks():
    m = subpage_mask()
    assert m.sum() == 384 and not m[0, 0] and m[0, 1] and m[1, 0]
    assert subpage_mask(mode="interleaved")[1].all()


def test_artefacts_noise_chess_dead_stuck_clip():
    rng = np.random.default_rng(1)
    am = ArtefactModel(netd_k=0.2, chess_sigma_c=0, row_sigma_c=0, col_sigma_c=0, vignetting_k=0,
                       n_dead=3, n_stuck=2, seed=4)
    f = am.apply(np.full((24, 32), 30.0), rng)
    assert np.isnan(f).sum() == 3 and (f == -40).sum() == 2
    good = f[np.isfinite(f) & (f > -40)]
    assert 0.15 < good.std() < 0.25
    # fixed pattern persists
    f2 = am.apply(np.full((24, 32), 30.0), rng)
    assert np.array_equal(np.isnan(f), np.isnan(f2))
    hot = ArtefactModel(netd_k=0, chess_sigma_c=0, row_sigma_c=0, col_sigma_c=0, vignetting_k=0)
    assert hot.apply(np.full((24, 32), 500.0), rng).max() == 300.0    # saturation at the reading cap


def test_chess_offset_and_vignetting():
    rng = np.random.default_rng(2)
    am = ArtefactModel(netd_k=0, chess_sigma_c=1.0, row_sigma_c=0, col_sigma_c=0, vignetting_k=0)
    f = am.apply(np.full((24, 32), 20.0), rng)
    m = subpage_mask()
    assert np.ptp(f[~m]) == 0 and np.ptp(f[m]) == 0 and f[m][0] != f[~m][0]
    v = ArtefactModel(netd_k=0, chess_sigma_c=0, row_sigma_c=0, col_sigma_c=0, vignetting_k=0.2)
    hot = np.full((24, 32), 40.0)
    g = v.apply(hot, rng, t_ref_c=20.0)
    assert g[0, 0] < g[12, 16] and g[0, 0] == pytest.approx(20 + 20 * 0.8, abs=1e-9)


def test_combine_subpages():
    a, b = np.zeros((24, 32)), np.ones((24, 32))
    c = combine_subpages(a, b)
    assert c.sum() == 384 and c[0, 1] == 1
