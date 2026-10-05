# NASA-INSPIRATION:
#   source:   NASA-IMPACT/espa-surface-reflectance@6051e02e8eb2909846fec5766a32d0ceefd9e8f6  ledaps/ledapsSrc/src/lndsr/clouds.c::cloud_detection_pass1 (avg_t6_clear / std_t6_clear per cell), fill_cld_diags, interpol_clddiags_1pixel
#   licence:  Unlicense (public domain)
#   role:     PORTED-IDEA (and ORACLE: tests/oracle/test_background_oracle.py ports the C loops literally)
#   what we took:   the thermal-band background as gridded statistics of CLEAR pixels: per grid cell the mean and std
#                   of clear pixels; empty cells filled from valid neighbours within growing distance (>= 3 values within
#                   4 cells, then >= 2 within 6, then any); per-pixel bilinear interpolation between the 4 nearest cell
#                   centres with LEDAPS's corner weights, renormalised over valid corners.
#   what we changed and why: NumPy instead of C; "clear" means not a hot-anomaly candidate (instead of not cloud);
#                   cell size 8 x 8 px for a 32 x 24 frame; LEDAPS weights fills by DISTANCE (not inverse distance);
#                   we keep that rule so the port is exact, and note it in docs/ORACLE_FINDINGS.md.
#   verified by:    tests/oracle/test_background_oracle.py::test_grid_background_matches_ledaps_port
"""Robust local background temperature for a 24 x 32 thermal frame.

* :func:`clean_frame`: dead / stuck / out-of-range pixels (NaN) replaced by the median of valid neighbours.
* :func:`median_background`: sliding-window median ignoring excluded (candidate hot) pixels (NaN-aware).
* :func:`grid_background`: LEDAPS-style gridded clear-pixel mean / std with gap fill and bilinear interpolation.
Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FILL = -9999.0


def clean_frame(frame: np.ndarray, bad: np.ndarray | None = None, valid_range=(-39.9, 300.0),
                max_iter: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(cleaned frame, bad-pixel mask). Bad = NaN, outside ``valid_range`` or flagged in ``bad``."""
    f = np.asarray(frame, float).copy()
    badm = ~np.isfinite(f) | (f < valid_range[0]) | (f > valid_range[1] + 1e-9)
    if bad is not None:
        badm |= np.asarray(bad, bool)
    f[badm] = np.nan
    if badm.all():
        raise ValueError("no valid pixel in frame")
    for _ in range(max_iter):
        miss = np.isnan(f)
        if not miss.any():
            break
        win = sliding_window_view(np.pad(f, 1, constant_values=np.nan), (3, 3))
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(win, axis=(2, 3))
        f[miss] = med[miss]
    f[np.isnan(f)] = np.nanmedian(f)
    return f, badm


def _nanmedian_quiet(a, axis):
    """NaN-ignoring median over the last two axes by sorting (same values as np.nanmedian, ~10x faster here)."""
    assert axis == (2, 3)
    w = a.reshape(a.shape[0], a.shape[1], -1)
    srt = np.sort(w, axis=-1)                       # NaN sorts to the end
    n = np.isfinite(w).sum(-1)
    lo = np.clip((n - 1) // 2, 0, w.shape[-1] - 1)
    hi = np.clip(n // 2, 0, w.shape[-1] - 1)
    v = 0.5 * (np.take_along_axis(srt, lo[..., None], -1)[..., 0] + np.take_along_axis(srt, hi[..., None], -1)[..., 0])
    return np.where(n > 0, v, np.nan)


def median_background(frame: np.ndarray, window: int = 9, exclude: np.ndarray | None = None) -> np.ndarray:
    """Sliding-window median of ``frame`` with ``exclude`` pixels ignored; edges use the available pixels."""
    f = np.asarray(frame, float).copy()
    if exclude is not None:
        f[np.asarray(exclude, bool)] = np.nan
    h = window // 2
    win = sliding_window_view(np.pad(f, h, constant_values=np.nan), (window, window))
    bg = _nanmedian_quiet(win, (2, 3))
    if np.isnan(bg).any():                       # a window with only excluded pixels: global clear median
        bg[np.isnan(bg)] = np.nanmedian(f)
    return bg


def robust_sigma(residual: np.ndarray, clear: np.ndarray | None = None, floor: float = 0.0) -> float:
    """1.4826 x median absolute deviation of the residual over clear pixels, at least ``floor``."""
    r = np.asarray(residual, float)
    if clear is not None:
        r = r[np.asarray(clear, bool)]
    r = r[np.isfinite(r)]
    if r.size < 3:
        return max(floor, 0.0)
    return max(float(1.4826 * np.median(np.abs(r - np.median(r)))), floor)


# ----------------------------------------------------------------------------- LEDAPS-style grid
def grid_cell_stats(frame: np.ndarray, clear: np.ndarray, cell=(8, 8), min_clear: int = 1):
    """Per-cell (mean, std, count) of clear pixels; cells with fewer than ``min_clear`` clear pixels -> FILL."""
    rows, cols = frame.shape
    ch, cw = cell
    nr, nc = math.ceil(rows / ch), math.ceil(cols / cw)
    avg = np.full((nr, nc), FILL)
    std = np.full((nr, nc), FILL)
    cnt = np.zeros((nr, nc), int)
    for i in range(nr):
        for j in range(nc):
            sl = (slice(i * ch, (i + 1) * ch), slice(j * cw, (j + 1) * cw))
            v = frame[sl][clear[sl] & np.isfinite(frame[sl])]
            cnt[i, j] = v.size
            if v.size >= min_clear:
                avg[i, j] = v.mean()
                std[i, j] = math.sqrt(max(np.mean(v * v) - v.mean() ** 2, 0.0))
    return avg, std, cnt


def fill_cells(avg: np.ndarray) -> np.ndarray:
    """LEDAPS ``fill_cld_diags`` gap fill: (>= 3 valid within 4 cells, then >= 2 within 6, then >= 1 within 10),
    each pass growing the square ring one cell at a time; value = sum(dist * v) / sum(dist) over ORIGINAL cells."""
    a = avg.copy()
    nr, nc = a.shape
    valid = a != FILL
    count = int(valid.sum())
    if count == 0:
        return a
    if count == 1:
        a[:] = a[valid][0]
        return a
    out = a.copy()
    for i in range(nr):
        for j in range(nc):
            for min_nb, max_dist in ((3, 4), (2, 6), (1, 10)):
                pas = 0
                while out[i, j] == FILL and pas < max_dist:
                    pas += 1
                    k0, k1 = max(0, i - pas), min(nr - 1, i + pas)
                    l0, l1 = max(0, j - pas), min(nc - 1, j + pas)
                    kk, ll = np.mgrid[k0:k1 + 1, l0:l1 + 1]
                    m = valid[k0:k1 + 1, l0:l1 + 1]
                    if m.sum() >= min_nb:
                        d = np.sqrt((kk - i) ** 2 + (ll - j) ** 2)[m]
                        if d.sum() != 0:
                            out[i, j] = float((d * a[k0:k1 + 1, l0:l1 + 1][m]).sum() / d.sum())
                if out[i, j] != FILL:
                    break
    return out


def interpolate_cells(cells: np.ndarray, shape, cell=(8, 8)) -> np.ndarray:
    """LEDAPS ``interpol_clddiags_1pixel`` bilinear interpolation of cell values to every pixel."""
    rows, cols = shape
    ch, cw = cell
    nr, nc = cells.shape
    hh, hw = (ch + 1) >> 1, (cw + 1) >> 1
    out = np.full(shape, FILL)
    for il in range(rows):
        gl = (il - hh) / ch
        l0 = max(int(gl), 0) if gl >= 0 else 0
        l2 = l0 + 1
        if l2 >= nr:
            l2 = nr - 1
            if l0 > 0:
                l0 -= 1
        for is_ in range(cols):
            gs = (is_ - hw) / cw
            s0 = max(int(gs), 0) if gs >= 0 else 0
            s1 = s0 + 1
            if s1 >= nc:
                s1 = nc - 1
                if s0 > 0:
                    s0 -= 1
            dl, ds = gl - l0, gs - s0
            w0 = (1 - dl) * (1 - ds)
            w1 = 1 - dl - w0
            w2 = 1 - ds - w0
            w3 = ds - w1
            pts = ((l0, s0, w0), (l0, s1, w1), (l2, s0, w2), (l2, s1, w3))
            n, sw, v = 0, 0.0, 0.0
            for (pl, ps, w) in pts:
                if cells[pl, ps] != FILL:
                    n += 1
                    sw += w
                    v += cells[pl, ps] * w
            if sw > 0 and n < 4:
                v /= sw
            elif sw == 0:
                v = FILL
            out[il, is_] = v
    return out


def grid_background(frame: np.ndarray, clear: np.ndarray | None = None, cell=(8, 8)):
    """(background (rows, cols), std map (rows, cols)) from gridded clear-pixel statistics (LEDAPS idea)."""
    f = np.asarray(frame, float)
    clear = np.isfinite(f) if clear is None else (np.asarray(clear, bool) & np.isfinite(f))
    avg, std, _ = grid_cell_stats(f, clear, cell)
    bg = interpolate_cells(fill_cells(avg), f.shape, cell)
    sd = interpolate_cells(fill_cells(std), f.shape, cell)
    bg[bg == FILL] = np.nanmedian(f[clear]) if clear.any() else np.nanmedian(f)
    sd[sd == FILL] = np.nan
    return bg, sd
