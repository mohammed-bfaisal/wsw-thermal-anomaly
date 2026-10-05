"""Threshold sweeps (ROC / PR) and bootstrap confidence intervals over SCENES (never over adjacent frames).

The sweep variable is the region score (peak excess / robust sigma). Run the detector with permissive thresholds,
then for each score threshold keep regions with score >= s. "ROC" here is the free-response form used for detection:
true-positive rate (region recall) against false alarms per frame. Self-contained (NumPy only).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def sweep_counts(scene_items: list[list[tuple[list[float], list[bool], int]]], thresholds) -> np.ndarray:
    """Counts per scene and threshold.

    ``scene_items[s]`` is a list of frames; each frame is (scores of detections, matched flag per detection,
    number of truth regions in that frame). Matching must be done once at the permissive setting: a detection's
    matched flag is whether it matched a truth region. Returns array (n_scenes, n_thr, 4) of tp, fp, n_truth, frames.
    Recall uses truth regions matched by at least one kept detection (each detection matches at most one truth).
    """
    th = np.asarray(thresholds, float)
    out = np.zeros((len(scene_items), len(th), 4))
    for s, frames in enumerate(scene_items):
        for scores, matched, n_truth in frames:
            sc = np.asarray(scores, float)
            mt = np.asarray(matched, bool)
            for k, t in enumerate(th):
                keep = sc >= t
                out[s, k, 0] += np.sum(keep & mt)
                out[s, k, 1] += np.sum(keep & ~mt)
            out[s, :, 2] += n_truth
            out[s, :, 3] += 1
    return out


def curves_from_counts(c: np.ndarray) -> dict[str, np.ndarray]:
    tp, fp, nt, fr = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"recall": tp / nt, "precision": np.where(tp + fp > 0, tp / (tp + fp), 1.0),
                "fa_per_frame": fp / fr}


def pooled_curves(counts: np.ndarray) -> dict[str, np.ndarray]:
    return curves_from_counts(counts.sum(axis=0))


def bootstrap_ci(counts: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95
                 ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Percentile CIs of the pooled curves by resampling SCENES with replacement."""
    rng = np.random.default_rng(seed)
    n = counts.shape[0]
    boots = {k: [] for k in ("recall", "precision", "fa_per_frame")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        cv = curves_from_counts(counts[idx].sum(axis=0))
        for k in boots:
            boots[k].append(cv[k])
    a = (1 - level) / 2
    return {k: (np.nanpercentile(np.array(v), 100 * a, axis=0), np.nanpercentile(np.array(v), 100 * (1 - a), axis=0))
            for k, v in boots.items()}


def bootstrap_stat(values_by_scene: list[Any], stat: Callable[[list[Any]], float], n_boot: int = 1000,
                   seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """(point estimate, lo, hi) of ``stat`` over scenes, resampling scenes with replacement."""
    rng = np.random.default_rng(seed)
    n = len(values_by_scene)
    est = float(stat(values_by_scene))
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        bs.append(stat([values_by_scene[i] for i in idx]))
    a = (1 - level) / 2
    return est, float(np.nanpercentile(bs, 100 * a)), float(np.nanpercentile(bs, 100 * (1 - a)))


def auc_pr(recall: np.ndarray, precision: np.ndarray) -> float:
    o = np.argsort(recall)
    r, p = np.asarray(recall)[o], np.asarray(precision)[o]
    ok = np.isfinite(r) & np.isfinite(p)
    return float(np.trapezoid(p[ok], r[ok])) if ok.sum() > 1 else float("nan")
