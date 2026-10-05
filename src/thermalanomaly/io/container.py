"""Record / replay container: one NPZ with frames, timestamps, optional pose and ambient temperature.

Keys: ``frames`` (N,24,32) float32 deg C, ``t`` (N,) s, optional ``pose`` (N,7) [x_m, y_m, alt_m, roll, pitch, yaw
(deg), valid], ``ambient_c`` (N,), ``fire_fraction`` (N,24,32) (truth; scoring only, never given to the detector)
and ``meta`` (a JSON string with at least ``source`` = SIMULATED | TWIN | REPLAY | REAL).
Self-contained (NumPy + json) so it can be vendored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .readers import as_frames

VALID_SOURCES = ("SIMULATED", "TWIN", "REPLAY", "REAL")


@dataclass
class FrameRecording:
    frames: np.ndarray
    t: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    pose: np.ndarray | None = None
    ambient_c: np.ndarray | None = None
    truth_fire_fraction: np.ndarray | None = None

    def __post_init__(self):
        self.frames = as_frames(self.frames)
        self.t = np.asarray(self.t, float).reshape(-1)
        if len(self.t) != len(self.frames):
            raise ValueError(f"{len(self.frames)} frames but {len(self.t)} timestamps")
        src = str(self.meta.get("source", "")).upper()
        if src not in VALID_SOURCES:
            raise ValueError(f"meta['source'] must be one of {VALID_SOURCES}, got {src!r}")
        self.meta["source"] = src

    @property
    def source(self) -> str:
        return self.meta["source"]

    def __len__(self) -> int:
        return len(self.frames)


def save_recording(path: str | Path, rec: FrameRecording) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {"frames": rec.frames.astype(np.float32), "t": rec.t.astype(np.float64),
                              "meta": np.array(json.dumps(rec.meta, sort_keys=True))}
    if rec.pose is not None:
        arrays["pose"] = np.asarray(rec.pose, np.float64)
    if rec.ambient_c is not None:
        arrays["ambient_c"] = np.asarray(rec.ambient_c, np.float64)
    if rec.truth_fire_fraction is not None:
        arrays["fire_fraction"] = np.asarray(rec.truth_fire_fraction, np.float32)
    np.savez_compressed(p, **arrays)
    return p


def load_recording(path: str | Path, with_truth: bool = False) -> FrameRecording:
    """Load an NPZ recording. Truth (``fire_fraction``) is returned only when ``with_truth`` is set (scoring)."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"])) if "meta" in z else {}
        meta.setdefault("source", "REPLAY")
        return FrameRecording(frames=z["frames"], t=z["t"], meta=meta,
                              pose=z["pose"] if "pose" in z else None,
                              ambient_c=z["ambient_c"] if "ambient_c" in z else None,
                              truth_fire_fraction=(z["fire_fraction"] if with_truth and "fire_fraction" in z
                                                   else None))
