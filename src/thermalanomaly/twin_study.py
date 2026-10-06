"""12.13 twin studies (Appendix T5, T8, T10): record e12 datasets from satsim in-process (event clock), score the
unchanged detector against the scenario's truth sidecar, sweep satsim's device profiles, rehearse faults.

satsim is imported lazily (only inside functions); the scoring half needs only NumPy and works on any recorded
dataset directory (thermal.npz + truth.json). The detector never sees truth: truth is read by
``io.satsim_dataset.load_truth_fire_fraction`` here, AFTER detection (tests/test_truth_invariant.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .io.satsim_dataset import load_truth_fire_fraction, read_dataset
from .metrics.regions import match_frame, score_sequence, select, truth_regions
from .thermal.detect import Detector, DetectorConfig

SCENARIO = "e12_thermal_field_fire"
PROFILES = ("nominal", "quiet", "harsh", "worst")
TWIN_SENTENCE = "This result is from the digital twin; it has not been measured on hardware."


def scenario_path(name: str = SCENARIO) -> Path:
    import satsim

    p = Path(satsim.__file__).resolve().parents[2] / "scenarios" / f"{name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"satsim scenario {p} not found")
    return p


def record_dataset(out: str | Path, profile: str = "nominal", seed: int | None = None,
                   duration_s: float | None = None, faults: list[dict] | None = None,
                   scenario: str = SCENARIO) -> dict[str, Any]:
    """``satsim dataset record`` in-process. ``faults``: satsim scenario fault entries (kind, at, duration, params)."""
    import yaml
    from satsim import dataset

    out = Path(out)
    src = scenario_path(scenario)
    if faults:
        doc = yaml.safe_load(src.read_text()) or {}
        doc["faults"] = list(faults)
        doc.pop("checks", None)                     # scenario checks assume a healthy sensor
        out.mkdir(parents=True, exist_ok=True)
        src = out.parent / f"{out.name}_scenario.yaml"
        src.write_text(yaml.safe_dump(doc, sort_keys=False))
    return dataset.record(src, out, profile=profile, seed=seed, duration_s=duration_s)


def detect_dataset(path: str | Path, det_cfg: dict | DetectorConfig | None = None):
    """Run the detector over a dataset's frames (no truth involved). Returns (recording, results)."""
    rec = read_dataset(path)
    cfg = det_cfg if isinstance(det_cfg, DetectorConfig) else DetectorConfig.from_dict(
        {**(det_cfg or {}), "alt_m": 40.0})
    det = Detector(cfg, source=rec.source)
    return rec, [det.process(f, t) for f, t in zip(rec.frames, rec.t)]


def score_dataset(path: str | Path, det_cfg: dict | DetectorConfig | None = None) -> dict[str, Any]:
    """Detect, THEN score against truth.json: alarm-level and region-level precision/recall, latency, FA."""
    rec, results = detect_dataset(path, det_cfg)
    truth = load_truth_fire_fraction(path)
    ff = _align_truth(rec.t, truth)
    gx_gy = _px_m(det_cfg)
    period = float(np.median(np.diff(rec.t))) if len(rec) > 1 else 1.0
    out: dict[str, Any] = {"source": rec.source, "frames": len(rec), "profile": rec.meta.get("profile"),
                           "seed": rec.meta.get("seed"), "scenario": rec.meta.get("scenario"),
                           "satsim_commit": rec.meta.get("satsim_commit"),
                           "degraded_frames": sum(r.quality != "OK" for r in results),
                           "max_bad_pixels": int(max((r.bad_pixels.sum() for r in results), default=0))}
    for which in ("alarms", "anomalies"):
        s = score_sequence(results, ff, period, gx_gy, which=which, source=rec.source)
        p = s.tp / (s.tp + s.fp) if s.tp + s.fp else (1.0 if s.fn == 0 else 0.0)
        r = s.tp / (s.tp + s.fn) if s.tp + s.fn else 1.0
        out[which] = {"tp": s.tp, "fp": s.fp, "fn": s.fn, "precision": p, "recall": r,
                      "f1": 2 * p * r / (p + r) if p + r else 0.0, "latency_s": s.latency_s,
                      "loc_err_m_median": float(np.median(s.loc_err_m)) if s.loc_err_m else None}
    # Per target: the scenario's largest truth region is the 320 C fire front (an alarm is expected), smaller ones
    # are the 60 C smouldering patch (below the burning rules: any anomaly class counts). Assumption valid for
    # e12_thermal_field_fire (fires of radius 4 m and 2 m); recorded in docs/TWIN_SENSITIVITY.md.
    hot_hit = hot_n = sm_hit = sm_n = alarm_fp = 0
    for res, f in zip(results, ff):
        tr = sorted(truth_regions(f), key=lambda t: -t.area_px_equiv)
        alarms = select(res.regions, "alarms")
        if tr:
            hot_n += 1
            hot_hit += bool(match_frame(alarms, tr[:1], res.labels).tp)
        for t in tr[1:]:
            sm_n += 1
            sm_hit += bool(match_frame(select(res.regions, "anomalies"), [t], res.labels).tp)
        alarm_fp += len(match_frame(alarms, tr, res.labels).fp)
    out["hot_fire_alarm_recall"] = hot_hit / hot_n if hot_n else float("nan")
    out["smoulder_anomaly_recall"] = sm_hit / sm_n if sm_n else float("nan")
    out["false_alarms"] = alarm_fp
    prec = hot_hit / (hot_hit + alarm_fp) if hot_hit + alarm_fp else 0.0
    rec_ = out["hot_fire_alarm_recall"] if hot_n else 0.0
    out["f1_hot"] = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
    out["sentence"] = TWIN_SENTENCE if rec.source == "TWIN" else ""
    return out


def _align_truth(t: np.ndarray, truth: dict) -> np.ndarray:
    """Truth fire fraction for each detector frame (nearest truth time; truth is logged per thermal frame)."""
    tt, ffs = truth["t"], truth["fire_fraction"]
    idx = np.clip(np.searchsorted(tt, t - 1e-9), 0, len(tt) - 1)
    prev = np.clip(idx - 1, 0, len(tt) - 1)
    idx = np.where(np.abs(tt[prev] - t) < np.abs(tt[idx] - t), prev, idx)
    return ffs[idx]


def _px_m(det_cfg) -> tuple[float, float]:
    from .thermal.geometry import SensorModel, pixel_size_nadir_m

    alt = 40.0
    if isinstance(det_cfg, DetectorConfig):
        alt = det_cfg.alt_m
    elif det_cfg and "alt_m" in det_cfg:
        alt = float(det_cfg["alt_m"])
    return pixel_size_nadir_m(alt, SensorModel())


def worst_case_choice(rows: list[dict], key: str = "f1", prefer: str | None = None) -> dict[str, Any]:
    """Pick the candidate whose WORST (minimum) score over all profile x seed runs is highest; the median breaks
    ties, then ``prefer`` (the current configuration) wins a remaining exact tie."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["candidate"], []).append(r[key])
    ranked = sorted(by.items(), key=lambda kv: (min(kv[1]), float(np.median(kv[1])), kv[0] == prefer), reverse=True)
    best, vals = ranked[0]
    return {"candidate": best, "worst": min(vals), "median": float(np.median(vals)),
            "table": {k: {"worst": min(v), "median": float(np.median(v)), "n": len(v)} for k, v in by.items()}}


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3g}"
    return str(v)


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
