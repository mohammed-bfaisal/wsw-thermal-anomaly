"""Read a ``satsim dataset record`` directory (satsim-dataset-v1) WITHOUT importing satsim (the replay path).

Frames come from ``thermal.npz`` (temps_c, t, subpage, ambient_c) and provenance from ``dataset.json``. Truth
(``truth.json``, satsim-truth-v1) is read only by :func:`load_truth_fire_fraction`, which lives here for scoring
code; the detector never calls it (tests/test_truth_invariant.py enforces that).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .container import FrameRecording


def read_dataset(path: str | Path) -> FrameRecording:
    d = Path(path)
    meta_doc = json.loads((d / "dataset.json").read_text()) if (d / "dataset.json").exists() else {}
    with np.load(d / "thermal.npz", allow_pickle=False) as z:
        frames = z["temps_c"].astype(np.float64)
        t = z["t"].astype(np.float64)
        ambient = z["ambient_c"].astype(np.float64) if "ambient_c" in z else None
        subpage = z["subpage"].astype(int).tolist() if "subpage" in z else None
    src = str(meta_doc.get("source", "twin")).upper()
    meta = {
        "source": src if src in ("TWIN", "REPLAY", "REAL", "SIMULATED") else "REPLAY",
        "dataset_dir": d.name,
        "scenario": (meta_doc.get("scenario") or {}).get("name"),
        "seed": meta_doc.get("seed"),
        "profile": meta_doc.get("profile"),
        "satsim_commit": meta_doc.get("satsim_commit"),
        "satsim_version": meta_doc.get("satsim_version"),
        "label": meta_doc.get("label", ""),
        "subpage": subpage,
    }
    return FrameRecording(frames=frames, t=t, meta=meta, ambient_c=ambient)


def load_truth_fire_fraction(path: str | Path) -> dict:
    """Scoring only: per-frame fire fraction (N,24,32), times, altitude and the fire list from truth.json."""
    d = Path(path)
    p = d / "truth.json" if d.is_dir() else d
    truth = json.loads(p.read_text())
    if truth.get("schema") != "satsim-truth-v1":
        raise ValueError(f"{p}: not a satsim-truth-v1 sidecar")
    tf = truth.get("thermal_frames", [])
    return {
        "t": np.array([f["t"] for f in tf], float),
        "alt_m": np.array([f.get("alt_m", np.nan) for f in tf], float),
        "fire_fraction": np.array([f["fire_fraction"] for f in tf], float),
        "fires": truth.get("fires", []),
        "source": str(truth.get("source", "twin")).upper(),
    }
