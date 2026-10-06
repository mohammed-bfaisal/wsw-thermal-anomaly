"""Readers for raw MLX90640 frames: 768 floats per frame (24 rows x 32 columns, degrees Celsius).

The Adafruit/Melexis driver's ``getFrame`` fills a flat list of 768 floats in row-major order (row 0 first,
32 values per row); these readers keep that order. Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROWS, COLS = 24, 32
FRAME_SHAPE = (ROWS, COLS)
N_PIXELS = ROWS * COLS


def as_frame(values) -> np.ndarray:
    """One frame as a float64 (24, 32) array from 768 values or a (24, 32) array."""
    a = np.asarray(values, dtype=np.float64)
    if a.shape == FRAME_SHAPE:
        return a.copy()
    if a.size != N_PIXELS:
        raise ValueError(f"an MLX90640 frame has {N_PIXELS} values, got shape {a.shape}")
    return a.reshape(FRAME_SHAPE)


def as_frames(values) -> np.ndarray:
    """A stack of frames (N, 24, 32) from (N, 768), (N, 24, 32), (768,) or (24, 32)."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim == 1 or a.shape == FRAME_SHAPE:
        return as_frame(a)[None]
    if a.ndim == 2 and a.shape[1] == N_PIXELS:
        return a.reshape(-1, ROWS, COLS)
    if a.ndim == 3 and a.shape[1:] == FRAME_SHAPE:
        return a.copy()
    raise ValueError(f"cannot interpret shape {a.shape} as MLX90640 frames")


def read_frames_csv(path: str | Path) -> np.ndarray:
    """CSV with one frame per line (768 comma-separated values) or 24 lines of 32 values per frame.

    Lines starting with '#' and one leading non-numeric header line are skipped. Empty cells become NaN
    (the detector treats them as dead pixels).
    """
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cells = [c.strip() for c in s.split(",")]
        try:
            rows.append([float(c) if c else np.nan for c in cells])
        except ValueError:
            if not rows:
                continue  # header line
            raise
    if not rows:
        raise ValueError(f"{path}: no numeric rows")
    widths = {len(r) for r in rows}
    if widths == {N_PIXELS}:
        return np.array(rows, float).reshape(-1, ROWS, COLS)
    if widths == {COLS} and len(rows) % ROWS == 0:
        return np.array(rows, float).reshape(-1, ROWS, COLS)
    raise ValueError(f"{path}: rows must hold 768 values (one frame) or 32 values (24 rows per frame); got {widths}")


def read_frames_npy(path: str | Path) -> np.ndarray:
    return as_frames(np.load(path, allow_pickle=False))


def write_frames_csv(path: str | Path, frames) -> None:
    f = as_frames(frames).reshape(-1, N_PIXELS)
    Path(path).write_text("\n".join(",".join(f"{v:.3f}" for v in row) for row in f) + "\n")


def read_raw(path: str | Path) -> np.ndarray:
    """Dispatch on suffix: .csv/.txt or .npy raw frames. Use ``load_recording`` for .npz containers."""
    p = Path(path)
    if p.suffix.lower() in (".csv", ".txt"):
        return read_frames_csv(p)
    if p.suffix.lower() == ".npy":
        return read_frames_npy(p)
    raise ValueError(f"unknown raw frame format {p.suffix!r} (expected .csv, .txt or .npy)")
