"""Evaluation on the simulator (all numbers SIMULATED): operating point and threshold sweep with scene bootstrap.

Scenes are split by seed; every frame of one scene goes into the same bootstrap unit, never adjacent frames apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..sim.scenes import SceneConfig, random_fire, simulate_sequence
from ..thermal.detect import Detector, DetectorConfig
from ..thermal.geometry import SensorModel
from .curves import bootstrap_ci, bootstrap_stat, pooled_curves, sweep_counts
from .regions import aggregate, match_frame, score_sequence, truth_regions

PERMISSIVE = {"z_high": 2.5, "z_low": 2.0, "abs_high_c": 0.3, "abs_low_c": 0.2, "min_pixels": 1}


@dataclass
class SceneSpec:
    seed: int
    cfg: SceneConfig
    n_frames: int
    onset_frame: int | None


def make_scene_set(n_scenes: int = 40, seed0: int = 1000, n_frames: int = 10, fire_prob: float = 0.7,
                   alts=(40.0, 50.0), netd_scale: float = 1.0, area_range=(0.5, 20.0), temp_range=(300.0, 800.0),
                   glint_prob: float = 0.1, max_roofs: int = 2, vibration_m: float = 0.1) -> list[SceneSpec]:
    """Mixed rice-field scenes (time of day, roofs, glint, fires). Deterministic from ``seed0``."""
    out = []
    for k in range(n_scenes):
        s = seed0 + k
        rng = np.random.default_rng(s)
        alt = float(alts[k % len(alts)])
        sensor = SensorModel(netd_1hz_k=0.1 * netd_scale)
        fires, onset = [], None
        if rng.random() < fire_prob:
            onset = int(rng.integers(2, max(3, n_frames // 2)))
            area = float(math.exp(rng.uniform(math.log(area_range[0]), math.log(area_range[1]))))
            fires = [random_fire(rng, alt, area, float(rng.uniform(*temp_range)), sensor=sensor,
                                 onset_s=onset * sensor.frame_period_s - 1e-6)]
        cfg = SceneConfig(alt_m=alt, seed=s, hour=float(rng.uniform(8, 16)), n_roofs=int(rng.integers(0, max_roofs + 1)),
                          glint_prob=glint_prob, fires=fires, sensor=sensor, vibration_m=vibration_m, oversample=4)
        out.append(SceneSpec(s, cfg, n_frames, onset))
    return out


def run_scene(spec: SceneSpec, det_cfg: dict | DetectorConfig | None = None):
    rec, infos, scene = simulate_sequence(spec.cfg, spec.n_frames)
    cfg = det_cfg if isinstance(det_cfg, DetectorConfig) else DetectorConfig.from_dict(
        {**(det_cfg or {}), "alt_m": spec.cfg.alt_m})
    d = Detector(cfg, source="SIMULATED")
    results = [d.process(f, t) for f, t in zip(rec.frames, rec.t)]
    return rec, results, scene


def evaluate(specs: list[SceneSpec], det_cfg: dict | None = None, which: str = "alarms",
             thresholds=None, n_boot: int = 500) -> dict[str, Any]:
    """Operating point (``det_cfg``) + permissive sweep; bootstrap CIs over scenes. All SIMULATED."""
    scores, sweep_items = [], []
    for sp in specs:
        rec, results, scene = run_scene(sp, det_cfg)
        scores.append(score_sequence(results, rec.truth_fire_fraction, sp.cfg.sensor.frame_period_s, scene.px_m,
                                     which=which, onset_frame=sp.onset_frame))
        _, perm, _ = run_scene(sp, {**(det_cfg or {}), **PERMISSIVE})
        frames = []
        for res, ff in zip(perm, rec.truth_fire_fraction):
            truths = truth_regions(ff)
            m = match_frame(res.regions, truths, res.labels)
            matched_ids = {id(d) for d, _, _ in m.tp}
            frames.append(([r.score for r in res.regions], [id(r) in matched_ids for r in res.regions], len(truths)))
        sweep_items.append(frames)
    agg = aggregate(scores)
    th = np.asarray(thresholds if thresholds is not None else np.linspace(2.5, 40, 31))
    counts = sweep_counts(sweep_items, th)
    curves = pooled_curves(counts)
    ci = bootstrap_ci(counts, n_boot=n_boot)

    def pooled(stat):
        def f(sc):
            a = aggregate(sc)
            return a[stat] if a[stat] is not None else float("nan")
        return f

    cis = {k: bootstrap_stat(scores, pooled(k), n_boot=n_boot) for k in ("precision", "recall", "f1", "fa_per_hour")}
    return {"source": "SIMULATED", "label": "SIMULATED - synthetic scenes, not field data", "which": which,
            "operating_point": agg, "ci95": cis, "thresholds": th.tolist(),
            "curves": {k: v.tolist() for k, v in curves.items()},
            "curves_ci95": {k: [lo.tolist(), hi.tolist()] for k, (lo, hi) in ci.items()},
            "per_scene": [s.to_dict() | {"seed": sp.seed, "alt_m": sp.cfg.alt_m, "has_fire": sp.onset_frame is not None}
                          for s, sp in zip(scores, specs)]}
