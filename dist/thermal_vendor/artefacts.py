"""Realistic MLX90640 frame artefacts, applied to an ideal apparent-temperature frame (deg C).

* temporal noise: white Gaussian, RMS = NETD at the refresh rate (see geometry.netd_at_rate);
* chess-pattern subpage difference: the two subpages are measured at different times with their own offsets, so
  subpage-1 pixels carry a per-frame offset ``N(0, chess_sigma_c)`` relative to subpage 0 (scene motion between
  subpages is rendered by the simulator, which combines two scenes through ``geometry.subpage_mask``);
* fixed-pattern row and column offsets (per sensor, persistent across frames);
* dead pixels (NaN, the detector interpolates them) and stuck pixels (a constant value);
* lens vignetting: the signal relative to the lens/package temperature falls off with radius,
  T' = T_ref + (T - T_ref) (1 - k r^2), r = 1 at the corners;
* the reading range -40 .. 300 deg C: values are clipped (saturation).
Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import COLS, RANGE_C, ROWS, subpage_mask


@dataclass
class FixedPattern:
    row_offset_c: np.ndarray
    col_offset_c: np.ndarray
    dead: np.ndarray            # bool (rows, cols): reads NaN
    stuck: np.ndarray           # bool (rows, cols): reads stuck_value_c
    stuck_value_c: float


@dataclass
class ArtefactModel:
    netd_k: float = 0.2                 # temporal noise RMS per frame (0.1 K at 1 Hz -> ~0.14 K at 2 Hz)
    chess_sigma_c: float = 0.15         # per-frame subpage-1 offset RMS
    row_sigma_c: float = 0.05           # fixed-pattern row offset RMS
    col_sigma_c: float = 0.05           # fixed-pattern column offset RMS
    n_dead: int = 0
    n_stuck: int = 0
    stuck_value_c: float = -40.0
    vignetting_k: float = 0.05          # 5 % signal loss at the corners
    reading_pattern: str = "chess"
    range_c: tuple[float, float] = RANGE_C
    seed: int = 0                       # fixed pattern is a property of one sensor
    _fp: FixedPattern | None = field(default=None, repr=False)

    def fixed_pattern(self, shape: tuple[int, int] = (ROWS, COLS)) -> FixedPattern:
        if self._fp is None or self._fp.dead.shape != shape:
            rng = np.random.default_rng(self.seed + 7919)
            rows, cols = shape
            idx = rng.permutation(rows * cols)
            dead = np.zeros(rows * cols, bool)
            dead[idx[: self.n_dead]] = True
            stuck = np.zeros(rows * cols, bool)
            stuck[idx[self.n_dead: self.n_dead + self.n_stuck]] = True
            self._fp = FixedPattern(rng.normal(0, self.row_sigma_c, rows), rng.normal(0, self.col_sigma_c, cols),
                                    dead.reshape(shape), stuck.reshape(shape), self.stuck_value_c)
        return self._fp

    def apply(self, ideal_c: np.ndarray, rng: np.random.Generator, t_ref_c: float | None = None) -> np.ndarray:
        """One measured frame from an ideal apparent-temperature frame. ``t_ref_c``: lens/package temperature."""
        f = np.asarray(ideal_c, float).copy()
        rows, cols = f.shape
        fp = self.fixed_pattern((rows, cols))
        if self.vignetting_k:
            ref = float(np.median(f)) if t_ref_c is None else float(t_ref_c)
            r, c = np.mgrid[:rows, :cols]
            rr = ((r - (rows - 1) / 2) / ((rows - 1) / 2)) ** 2 + ((c - (cols - 1) / 2) / ((cols - 1) / 2)) ** 2
            f = ref + (f - ref) * (1.0 - self.vignetting_k * rr / 2.0)
        f += fp.row_offset_c[:, None] + fp.col_offset_c[None, :]
        if self.chess_sigma_c:
            f += subpage_mask(rows, cols, self.reading_pattern) * rng.normal(0, self.chess_sigma_c)
        if self.netd_k:
            f += rng.normal(0, self.netd_k, f.shape)
        f = np.clip(f, *self.range_c)
        f[fp.stuck] = fp.stuck_value_c
        f[fp.dead] = np.nan
        return f


def combine_subpages(frame_sub0: np.ndarray, frame_sub1: np.ndarray, pattern: str = "chess") -> np.ndarray:
    """A full frame whose subpage-0 pixels come from ``frame_sub0`` and subpage-1 pixels from ``frame_sub1``.

    Used to render motion between the two subpage exposures (the chessboard artefact of a moving scene).
    """
    m = subpage_mask(*frame_sub0.shape, mode=pattern)
    return np.where(m, frame_sub1, frame_sub0)
