"""12.7 evaluation metrics: matching, P/R/F1, false alarms, latency, localisation, area, curves, bootstrap."""

import math

import numpy as np
import pytest

from thermalanomaly.metrics.curves import bootstrap_ci, bootstrap_stat, pooled_curves, sweep_counts
from thermalanomaly.metrics.evaluate import evaluate, make_scene_set
from thermalanomaly.metrics.regions import (
    SequenceScore,
    aggregate,
    match_frame,
    score_sequence,
    select,
    truth_regions,
)
from thermalanomaly.sim.subpixel import fraction_for_excess
from thermalanomaly.thermal.detect import Detector


def ff_with_blob(r=8, c=10, frac=0.5):
    ff = np.zeros((24, 32))
    ff[r:r + 2, c:c + 2] = frac
    return ff


def test_truth_regions_weighted_centroid_and_area():
    ff = np.zeros((24, 32))
    ff[5, 5], ff[5, 6] = 0.75, 0.25
    t = truth_regions(ff)
    assert len(t) == 1 and t[0].centroid_rc == (5.0, 5.25) and t[0].area_px_equiv == 1.0


def test_matching_one_to_one():
    t = truth_regions(ff_with_blob())
    dets = [{"centroid_rc": (8.6, 10.4)}, {"centroid_rc": (8.4, 10.6)}, {"centroid_rc": (20, 30)}]
    m = match_frame(dets, t)
    assert len(m.tp) == 1 and len(m.fp) == 2 and not m.fn


def test_score_sequence_counts_latency_and_errors():
    d = Detector({"persist_frames": 2})
    rng = np.random.default_rng(0)
    frames, ffs = [], []
    for k in range(6):
        f = 30 + rng.normal(0, 0.2, (24, 32))
        ff = np.zeros((24, 32))
        if k >= 2:
            f[8:10, 10:12] += 120
            ff[8:10, 10:12] = float(fraction_for_excess(120.0, 600.0, 30.0))   # consistent with the 600 C model
        frames.append(f)
        ffs.append(ff)
    res = [d.process(f, k) for k, f in enumerate(frames)]
    s = score_sequence(res, np.array(ffs), 1.0, (1.3, 1.05), which="alarms")
    assert s.tp == 3 and s.fn == 1 and s.fp == 0          # alarm needs 2 frames: frame 2 is a miss
    assert s.latency_frames == 1 and s.latency_s == 1.0
    assert s.recall == 0.75 and s.precision == 1.0 and s.f1 == pytest.approx(6 / 7)
    assert max(s.loc_err_m) < 0.5 and all(abs(a) < 0.6 for a in s.area_rel_err)
    s2 = score_sequence(res, np.array(ffs), 1.0, (1.3, 1.05), which="burning")
    assert s2.tp == 4 and s2.latency_frames == 0


def test_false_alarm_rates_and_source_mixing_refused():
    s = SequenceScore("SIMULATED", 100, 0, 2, 0, 1.0, [], [], float("nan"), float("nan"))
    assert s.fa_per_frame == 0.02 and s.fa_per_hour == pytest.approx(72.0)
    t = SequenceScore("TWIN", 10, 1, 0, 0, 1.0, [], [], 0.0, 0.0)
    with pytest.raises(ValueError):
        aggregate([s, t])
    assert aggregate([s])["fa_per_hour"] == pytest.approx(72.0)


def test_select_modes():
    regs = [{"alarm": True, "cls": "burning_hotspot"}, {"alarm": False, "cls": "warm_dry"},
            {"alarm": False, "cls": "normal"}]
    assert [len(select(regs, w)) for w in ("alarms", "burning", "anomalies", "all")] == [1, 1, 2, 3]


def test_sweep_curves_monotone_and_bootstrap():
    rng = np.random.default_rng(1)
    scenes = []
    for _ in range(10):
        frames = []
        for _ in range(5):
            n = 3
            sc = list(rng.uniform(0, 10, n)) + [15.0]
            frames.append((sc, [False] * n + [True], 1))
        scenes.append(frames)
    th = np.linspace(0, 20, 21)
    c = sweep_counts(scenes, th)
    cv = pooled_curves(c)
    assert np.all(np.diff(cv["fa_per_frame"]) <= 1e-12) and np.all(np.diff(cv["recall"]) <= 1e-12)
    assert cv["recall"][0] == 1.0 and cv["recall"][-1] == 0.0
    lo, hi = bootstrap_ci(c, n_boot=200)["fa_per_frame"]
    assert np.all(lo <= cv["fa_per_frame"] + 1e-9) and np.all(hi >= cv["fa_per_frame"] - 1e-9)
    est, a, b = bootstrap_stat([1, 2, 3, 4, 5], lambda v: float(np.mean(v)), n_boot=300)
    assert a <= est <= b and est == 3


def test_evaluate_small_scene_set_runs_and_is_labelled():
    specs = make_scene_set(n_scenes=4, n_frames=5, fire_prob=1.0, area_range=(4, 8), temp_range=(500, 600))
    out = evaluate(specs, n_boot=50)
    assert out["source"] == "SIMULATED" and "SIMULATED" in out["label"]
    op = out["operating_point"]
    assert op["scenes"] == 4 and op["recall"] > 0.5 and not math.isnan(op["precision"])
    assert len(out["curves"]["recall"]) == len(out["thresholds"])
