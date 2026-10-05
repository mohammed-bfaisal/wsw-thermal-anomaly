"""12.8 detection-limit study helpers (SIMULATED)."""

import math

import numpy as np
import pytest

from thermalanomaly.metrics.detlimit import (
    CONDITIONS,
    area_at_probability,
    detection_probability,
    poisson_upper95,
    run_trial,
    scene_cfg,
)


def test_area_at_probability_log_interpolation():
    a = [0.01, 0.1, 1.0]
    assert area_at_probability(a, [0.0, 0.5, 1.0], 0.5) == pytest.approx(0.1)
    assert area_at_probability(a, [0.0, 0.0, 1.0], 0.5) == pytest.approx(math.sqrt(0.1))   # midway in log area
    assert area_at_probability(a, [0.0, 0.2, 0.4], 0.9) == math.inf
    assert area_at_probability(a, [0.95, 1.0, 1.0], 0.9) == 0.01
    # a noisy dip does not move the crossing back (monotone envelope)
    assert area_at_probability([1, 2, 3, 4], [0.0, 0.95, 0.8, 1.0], 0.9) < 2.0


def test_poisson_upper_bound():
    assert poisson_upper95(0) == pytest.approx(2.9957, abs=1e-3)      # -ln(0.05)
    assert poisson_upper95(3) == pytest.approx(7.7537, abs=1e-3)


def test_large_fire_detected_small_fire_not():
    assert detection_probability(40.0, [2.0], 400.0, "baseline", 4, seed0=5)[0] == 1.0
    assert detection_probability(40.0, [0.0005], 100.0, "baseline", 4, seed0=5)[0] == 0.0


def test_fire_free_trial_has_no_detection():
    r = run_trial(40.0, None, 0.0, seed=3, n_frames=5)
    assert r["detected"] is False and r["false_alarms"] == 0 and r["frames"] == 5


def test_conditions_change_one_factor():
    base = scene_cfg(40.0, 1, "baseline")
    assert scene_cfg(40.0, 1, "netd_x4").sensor.netd_1hz_k == pytest.approx(4 * base.sensor.netd_1hz_k)
    assert scene_cfg(40.0, 1, "motion").vibration_m > base.vibration_m
    assert scene_cfg(40.0, 1, "sun").n_roofs == 2 and base.n_roofs == 0
    assert scene_cfg(40.0, 1, "chess_x4").artefacts.chess_sigma_c == pytest.approx(0.6)
    assert set(CONDITIONS) == {"baseline", "motion", "sun", "netd_x4", "chess_x4"}


def test_detection_probability_deterministic():
    a = detection_probability(50.0, [0.05], 200.0, "baseline", 3, seed0=11)
    b = detection_probability(50.0, [0.05], 200.0, "baseline", 3, seed0=11)
    assert np.array_equal(a, b)
