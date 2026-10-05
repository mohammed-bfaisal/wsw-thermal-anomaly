# NASA-INSPIRATION:
#   source:   nasa-jpl/tos2ca-fortracc-module@a607c89266249a9878aed571f8981ad430e9662e  src/fortracc_module/objects.py::Scene._connected_components
#   licence:  Caltech BSD-3-style ("ALL RIGHTS RESERVED" header + redistribution terms) - method followed, no code copied
#   role:     PORTED-IDEA (and ORACLE in tests/oracle/test_tos2ca_oracle.py)
#   what we took:   label a binary mask with 8-connectivity (connectivity=2), drop components below min_size,
#                   then describe each component by its region properties (area, centroid, bounding box).
#   what we changed and why: scipy.ndimage.label + a small regionprops reimplementation instead of skimage
#                   (Pi 5 friendly, vendorable); integer labels instead of '{timestamp}.{id}' strings.
#   verified by:    tests/oracle/test_tos2ca_oracle.py::test_components_match_tos2ca_scene,
#                   tests/oracle/test_components_oracle.py::test_identical_labels_1000_random_masks
"""Connected components and region statistics (scipy.ndimage; no scikit-image needed at run time)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

STRUCT = {1: ndimage.generate_binary_structure(2, 1), 2: np.ones((3, 3), bool)}


def label(mask: np.ndarray, connectivity: int = 2, min_size: int = 1) -> tuple[np.ndarray, int]:
    """Integer labels 1..n of the components of ``mask`` (0 = background), components < ``min_size`` removed.

    Labels are renumbered in raster order of each component's first pixel (the order skimage.measure.label uses).
    """
    m = np.asarray(mask, bool)
    lab, n = ndimage.label(m, structure=STRUCT[connectivity])
    if n == 0:
        return lab, 0
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    keep = sizes >= min_size
    keep[0] = False
    new = np.zeros(n + 1, int)
    new[keep] = np.arange(1, keep.sum() + 1)        # ndimage numbers in raster order of first pixel already
    return new[lab], int(keep.sum())


@dataclass
class RegionProps:
    label: int
    area: int
    centroid: tuple[float, float]         # (row, col)
    bbox: tuple[int, int, int, int]       # (min_row, min_col, max_row + 1, max_col + 1), skimage convention
    coords: np.ndarray                    # (n, 2) row, col
    perimeter: float                      # number of exposed pixel edges (4-neighbourhood)
    max_intensity: float = np.nan
    mean_intensity: float = np.nan

    @property
    def compactness(self) -> float:
        """Isoperimetric ratio 4 pi A / P^2 with the pixel-edge perimeter (1 for a disk in the continuum limit;
        a single pixel gives pi/4 = 0.785; long thin regions approach 0)."""
        return float(4 * np.pi * self.area / self.perimeter**2) if self.perimeter > 0 else 0.0


def regionprops(labels: np.ndarray, intensity: np.ndarray | None = None) -> list[RegionProps]:
    out = []
    n = int(labels.max()) if labels.size else 0
    if n == 0:
        return out
    padded = np.pad(labels, 1)
    objs = ndimage.find_objects(labels)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub = labels[sl] == i
        rr, cc = np.nonzero(sub)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        # exposed edges: neighbours (4-connected) that are not this label
        pr, pc = rr + 1, cc + 1
        per = sum(int(np.sum(padded[pr + dr, pc + dc] != i)) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        rp = RegionProps(label=i, area=len(rr), centroid=(float(rr.mean()), float(cc.mean())),
                         bbox=(sl[0].start, sl[1].start, sl[0].stop, sl[1].stop),
                         coords=np.stack([rr, cc], 1), perimeter=float(per))
        if intensity is not None:
            v = intensity[rr, cc]
            rp.max_intensity = float(np.nanmax(v)) if np.isfinite(v).any() else np.nan
            rp.mean_intensity = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        out.append(rp)
    return out


def hysteresis_mask(low: np.ndarray, high: np.ndarray, connectivity: int = 2) -> np.ndarray:
    """Pixels of ``low`` connected (8-neighbourhood) to at least one pixel of ``high``."""
    lab, n = ndimage.label(low, structure=STRUCT[connectivity])
    if n == 0:
        return np.zeros_like(low, bool)
    seeds = np.unique(lab[high & low])
    seeds = seeds[seeds > 0]
    return np.isin(lab, seeds)
