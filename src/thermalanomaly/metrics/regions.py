"""Region-level evaluation against ground truth (scoring code only; the detector never imports this module).

Truth regions come from a per-pixel fire-fraction map (our simulator or satsim's truth sidecar): pixels with
fraction >= ``ff_min`` grouped with 8-connectivity; centroid weighted by fraction; true area = sum(fraction) x pixel
area. A detected region matches a truth region when their centroids are within ``max_dist_px`` pixels OR their masks
have IoU >= ``min_iou``; one-to-one greedy matching by distance. Every number is labelled with its source
(SIMULATED / TWIN / REPLAY / REAL). Self-contained (NumPy + SciPy) so it can be vendored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage


@dataclass
class TruthRegion:
    label: int
    centroid_rc: tuple[float, float]
    area_px_equiv: float          # sum of fire fraction (pixel-area units)
    mask: np.ndarray


def truth_regions(fire_fraction: np.ndarray, ff_min: float = 0.02) -> list[TruthRegion]:
    ff = np.asarray(fire_fraction, float)
    lab, n = ndimage.label(ff >= ff_min, structure=np.ones((3, 3), bool))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        w = ff * m
        r, c = np.nonzero(m)
        wt = w[r, c]
        out.append(TruthRegion(i, (float((r * wt).sum() / wt.sum()), float((c * wt).sum() / wt.sum())),
                               float(wt.sum()), m))
    return out


@dataclass
class FrameMatch:
    tp: list[tuple[Any, TruthRegion, float]] = field(default_factory=list)   # (detection, truth, distance px)
    fp: list[Any] = field(default_factory=list)
    fn: list[TruthRegion] = field(default_factory=list)


def _det_centroid(d) -> tuple[float, float]:
    return tuple(d.centroid_rc) if hasattr(d, "centroid_rc") else tuple(d["centroid_rc"])


def _det_mask(d, labels: np.ndarray | None):
    if labels is None or not hasattr(d, "label"):
        return None
    return labels == d.label


def match_frame(dets: list, truths: list[TruthRegion], labels: np.ndarray | None = None,
                max_dist_px: float = 2.0, min_iou: float = 0.1) -> FrameMatch:
    pairs = []
    for i, d in enumerate(dets):
        dc = _det_centroid(d)
        dm = _det_mask(d, labels)
        for j, t in enumerate(truths):
            dist = float(np.hypot(dc[0] - t.centroid_rc[0], dc[1] - t.centroid_rc[1]))
            iou = 0.0
            if dm is not None:
                inter = np.logical_and(dm, t.mask).sum()
                iou = inter / max(np.logical_or(dm, t.mask).sum(), 1)
            if dist <= max_dist_px or iou >= min_iou:
                pairs.append((dist, i, j))
    pairs.sort()
    used_d, used_t = set(), set()
    fm = FrameMatch()
    for dist, i, j in pairs:
        if i in used_d or j in used_t:
            continue
        used_d.add(i)
        used_t.add(j)
        fm.tp.append((dets[i], truths[j], dist))
    fm.fp = [d for i, d in enumerate(dets) if i not in used_d]
    fm.fn = [t for j, t in enumerate(truths) if j not in used_t]
    return fm


def select(regions: list, which: str = "alarms") -> list:
    """Which reported regions count as detections: ``alarms`` (confirmed burning), ``burning`` (burning class,
    confirmed or not), ``anomalies`` (warm_dry or burning) or ``all``."""
    get = (lambda r, k: getattr(r, k)) if regions and hasattr(regions[0], "cls") else (lambda r, k: r[k])
    if which == "alarms":
        return [r for r in regions if get(r, "alarm")]
    if which == "burning":
        return [r for r in regions if get(r, "cls") == "burning_hotspot"]
    if which == "anomalies":
        return [r for r in regions if get(r, "cls") in ("warm_dry", "burning_hotspot")]
    if which == "all":
        return list(regions)
    raise ValueError(f"unknown selection {which!r}")


@dataclass
class SequenceScore:
    source: str
    frames: int
    tp: int
    fp: int
    fn: int
    frame_period_s: float
    loc_err_m: list[float]
    area_rel_err: list[float]
    latency_frames: float | None       # first matched detection at or after onset; None if never; nan if no fire
    latency_s: float | None

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else float("nan")

    @property
    def fa_per_frame(self) -> float:
        return self.fp / self.frames if self.frames else float("nan")

    @property
    def fa_per_hour(self) -> float:
        return self.fa_per_frame * 3600.0 / self.frame_period_s

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "frames": self.frames, "tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": self.precision, "recall": self.recall, "f1": self.f1,
                "fa_per_frame": self.fa_per_frame, "fa_per_hour": self.fa_per_hour,
                "loc_err_m_median": float(np.median(self.loc_err_m)) if self.loc_err_m else None,
                "area_rel_err_median": float(np.median(self.area_rel_err)) if self.area_rel_err else None,
                "latency_frames": self.latency_frames, "latency_s": self.latency_s}


def score_sequence(results: list, fire_fractions: np.ndarray, frame_period_s: float, pixel_m: tuple[float, float],
                   which: str = "alarms", source: str = "SIMULATED", ff_min: float = 0.02, max_dist_px: float = 2.0,
                   onset_frame: int | None = None) -> SequenceScore:
    """Score a list of detector FrameResults against per-frame truth fire fractions."""
    tp = fp = fn = 0
    loc, area = [], []
    first_hit = None
    gx, gy = pixel_m
    fire_frames = [i for i, ff in enumerate(fire_fractions) if np.max(ff) >= ff_min]
    onset = onset_frame if onset_frame is not None else (fire_frames[0] if fire_frames else None)
    for i, (res, ff) in enumerate(zip(results, fire_fractions)):
        dets = select(res.regions, which)
        truths = truth_regions(ff, ff_min)
        m = match_frame(dets, truths, res.labels, max_dist_px)
        tp += len(m.tp)
        fp += len(m.fp)
        fn += len(m.fn)
        for d, t, _ in m.tp:
            dr, dc = _det_centroid(d)
            loc.append(float(np.hypot((dr - t.centroid_rc[0]) * gy, (dc - t.centroid_rc[1]) * gx)))
            if t.area_px_equiv > 0 and not getattr(d, "area_lower_bound", False):   # saturated: lower bound only
                est = getattr(d, "fire_area_m2_est", None)
                det_px = est / (gx * gy) if est is not None and est > 0 else d.area_px
                area.append((det_px - t.area_px_equiv) / t.area_px_equiv)
        if m.tp and first_hit is None and onset is not None and i >= onset:
            first_hit = i
    if onset is None:
        lat_f = lat_s = float("nan")
    elif first_hit is None:
        lat_f = lat_s = None
    else:
        lat_f = float(first_hit - onset)
        lat_s = lat_f * frame_period_s
    return SequenceScore(source, len(results), tp, fp, fn, frame_period_s, loc, area, lat_f, lat_s)


def aggregate(scores: list[SequenceScore]) -> dict[str, Any]:
    """Pooled counts over sequences (scenes)."""
    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    fn = sum(s.fn for s in scores)
    frames = sum(s.frames for s in scores)
    period = scores[0].frame_period_s if scores else float("nan")
    lats = [s.latency_s for s in scores if s.latency_s is not None and s.latency_s == s.latency_s]
    missed = sum(1 for s in scores if s.latency_s is None)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    srcs = sorted({s.source for s in scores})
    if len(srcs) > 1:
        raise ValueError(f"refusing to mix sources in one aggregate: {srcs}")
    return {"source": srcs[0] if srcs else "NONE", "scenes": len(scores), "frames": frames, "tp": tp, "fp": fp,
            "fn": fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p == p and r == r and p + r > 0 else float("nan"),
            "fa_per_frame": fp / frames if frames else float("nan"),
            "fa_per_hour": (fp / frames) * 3600.0 / period if frames else float("nan"),
            "latency_s_median": float(np.median(lats)) if lats else None, "fires_never_detected": missed,
            "loc_err_m_median": float(np.median([v for s in scores for v in s.loc_err_m]))
            if any(s.loc_err_m for s in scores) else None,
            "area_rel_err_median": float(np.median([v for s in scores for v in s.area_rel_err]))
            if any(s.area_rel_err for s in scores) else None}
