# NASA-INSPIRATION:
#   source:   nasa-jpl/ROSCO@226d0889c1c0ab09e9f168dacfaf02d74f24564d  RockDetector/AH_Rocks.c::get_gamma_image, get_gMET_threshold, gMET_shadows
#   licence:  Apache-2.0
#   role:     PORTED-IDEA
#   what we took:   Gamma Maximum Entropy Thresholding (gMET): gamma-stretch an 8-bit image with the LUT
#                   g(i) = min(255, int(i + 255 (i/255)^(1/gamma))), then pick the histogram threshold t maximising
#                   H_black(t) + H_white(t) (Kapur entropy of the two classes); then components, then score/filter.
#   what we changed and why: ROSCO segments DARK shadows (below t); we segment HOT pixels (above t) of the
#                   background-excess image, quantised to 8 bits over [0, excess_max]; a floor (abs_min_excess_c) keeps
#                   the automatic threshold from dropping into the noise when the frame has no anomaly at all.
#   verified by:    tests/test_autothresh.py::test_gmet_matches_reference_loop, ::test_auto_threshold_separates_bimodal
"""Automatic threshold (optional, behind ``threshold_mode: auto``): ROSCO's gMET idea applied to excess maps.

Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

import numpy as np

HISTLEN = 256


def gamma_lut(gamma: float) -> np.ndarray:
    i = np.arange(HISTLEN, dtype=float)
    return np.minimum((i + 255.0 * (i / 255.0) ** (1.0 / gamma)).astype(int), 255)


def gmet_threshold(img_u8: np.ndarray) -> int:
    """ROSCO get_gMET_threshold on an 8-bit image (already gamma-adjusted): index of maximum total entropy."""
    hist = np.bincount(np.asarray(img_u8, np.uint8).ravel(), minlength=HISTLEN).astype(float)
    p = hist / hist.sum()
    pt = np.cumsum(p)
    eps = np.finfo(float).tiny
    best_j, best_t = None, 0
    for t in range(HISTLEN):
        hb = 0.0
        if pt[t] > eps:
            q = p[: t + 1][p[: t + 1] > eps] / pt[t]
            hb = float(-(q * np.log(q)).sum())
        hw = 0.0
        pw = 1.0 - pt[t]
        if pw > eps:
            q = p[t + 1:][p[t + 1:] > eps] / pw
            hw = float(-(q * np.log(q)).sum())
        j = hb + hw
        if best_j is None or j > best_j:
            best_j, best_t = j, t
    return best_t


def auto_excess_threshold(excess_c: np.ndarray, gamma: float = 1.0, excess_max_c: float | None = None,
                          abs_min_excess_c: float = 1.0) -> float:
    """Threshold in deg C of excess for hot-pixel segmentation (gMET on the 8-bit quantised excess map).

    ``gamma`` = 1 disables ROSCO's stretch beyond the identity-plus-linear LUT; ROSCO uses 2-9 for dark shadows.
    """
    e = np.asarray(excess_c, float)
    e = np.where(np.isfinite(e), e, 0.0)
    top = float(excess_max_c if excess_max_c is not None else max(np.max(e), abs_min_excess_c * 2))
    q = np.clip(np.round(np.clip(e, 0, top) / top * 255.0), 0, 255).astype(np.uint8)
    g = gamma_lut(gamma)[q] if gamma != 1.0 else q
    t = gmet_threshold(g)
    if gamma != 1.0:                                    # map the gamma-domain threshold back to excess
        inv = np.searchsorted(gamma_lut(gamma), t + 1) - 1
        t = int(max(inv, 0))
    return max((t + 0.5) / 255.0 * top, abs_min_excess_c)
