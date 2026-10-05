"""12.3 sub-pixel mixing physics: limits, monotonicity, saturation, inverse, detection limits."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from thermalanomaly.sim.subpixel import (
    apparent_temperature_c,
    detection_limit_table,
    excess_c,
    fraction_for_excess,
    min_detectable_area_m2,
    saturation_fraction,
)
from thermalanomaly.thermal.geometry import pixel_area_m2


@pytest.mark.parametrize("mode", ["sb", "band"])
def test_limits(mode):
    assert apparent_temperature_c(0.0, 600, 30, mode) == pytest.approx(30, abs=1e-6)
    assert apparent_temperature_c(1.0, 250, 30, mode) == pytest.approx(250, abs=0.05)
    assert apparent_temperature_c(1.0, 600, 30, mode) == 300.0          # saturates at the sensor cap
    assert apparent_temperature_c(1.0, 600, 30, mode, cap=False) == pytest.approx(600, abs=0.1)


def test_stefan_boltzmann_closed_form():
    f, tf, tb = 0.1, 500.0, 30.0
    expect = (f * (tf + 273.15) ** 4 + (1 - f) * (tb + 273.15) ** 4) ** 0.25 - 273.15
    assert apparent_temperature_c(f, tf, tb) == pytest.approx(expect, abs=1e-9)


@settings(max_examples=200, deadline=None)
@given(st.floats(0, 0.99), st.floats(0.001, 0.01), st.floats(60, 1000), st.floats(0, 45))
def test_monotonic_in_fraction(f, df, tf, tb):
    a = apparent_temperature_c(f, tf, tb, cap=False)
    b = apparent_temperature_c(min(f + df, 1.0), tf, tb, cap=False)
    assert b >= a - 1e-9 and tb - 1e-9 <= a <= tf + 1e-9


@settings(max_examples=100, deadline=None)
@given(st.floats(0.001, 0.5), st.floats(320, 1000), st.floats(0, 45))
def test_inverse_roundtrip(f, tf, tb):
    dt = excess_c(f, tf, tb, cap=False)
    assert fraction_for_excess(dt, tf, tb) == pytest.approx(f, rel=1e-6)


def test_radiance_mixing_is_not_linear_in_temperature():
    # radiance mixing: 1 % of a 600 C fire over 30 C raises the pixel by MORE than 1 % of the 570 K difference
    assert excess_c(0.01, 600, 30) > 0.01 * 570


def test_band_model_is_less_sensitive_than_stefan_boltzmann_for_hot_fires():
    assert excess_c(0.01, 600, 30, "band") < excess_c(0.01, 600, 30, "sb")


def test_saturation_fraction():
    assert math.isinf(saturation_fraction(250, 30))
    fs = saturation_fraction(800, 30)
    assert 0 < fs < 1
    assert apparent_temperature_c(fs * 1.01, 800, 30) == 300.0


def test_min_detectable_area():
    pa = pixel_area_m2(40)
    a_best = min_detectable_area_m2(40, 500, 30, 3.0)
    a_worst = min_detectable_area_m2(40, 500, 30, 3.0, phase="worst")
    assert 0 < a_best < pa and a_worst == pytest.approx(4 * a_best)
    assert min_detectable_area_m2(50, 500, 30, 3.0) > a_best          # higher altitude -> larger pixel
    assert min_detectable_area_m2(40, 800, 30, 3.0) < a_best          # hotter fire -> smaller area
    assert math.isinf(min_detectable_area_m2(40, 32, 30, 3.0))        # a 2 C hotter patch never gives 3 C


def test_detection_limit_table_labels():
    rows = detection_limit_table()
    assert len(rows) == 2 * 3 * 2 * 3
    assert all("SIMULATED" in r["label"] for r in rows)
    r40 = [r for r in rows if r["alt_m"] == 40 and r["flame_c"] == 500 and r["background_c"] == 25
           and r["threshold_excess_c"] == 3][0]
    assert r40["min_area_best_m2"] < 0.1                              # few hundred cm^2 in the ideal model
    assert np.isfinite(r40["fraction_needed"])
