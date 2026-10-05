"""12.9(a) connected components + region statistics vs scikit-image (the library tos2ca's Scene uses), with a
scipy.ndimage reference as the fallback when scikit-image is absent. 1,000 random binary masks."""

import numpy as np
import pytest
from scipy import ndimage

from thermalanomaly.thermal.components import label, regionprops


def _masks(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    for k in range(n):
        p = rng.uniform(0.15, 0.75)
        m = rng.random((24, 32)) < p
        if k % 3 == 0:
            m = ndimage.binary_opening(m)
        yield k, m


def _canonical(lab):
    """Relabel in raster order of first pixel (label-numbering independent)."""
    out = np.zeros_like(lab)
    seen = {}
    for v in lab.ravel():
        if v and v not in seen:
            seen[v] = len(seen) + 1
    for v, nv in seen.items():
        out[lab == v] = nv
    return out


def test_identical_labels_1000_random_masks_scipy_reference():
    for k, m in _masks():
        ours, n = label(m, connectivity=2)
        ref, nref = ndimage.label(m, structure=np.ones((3, 3)))
        assert n == nref and np.array_equal(ours, _canonical(ref)), k


def test_identical_labels_and_props_vs_skimage_1000_masks():
    measure = pytest.importorskip("skimage.measure", reason="scikit-image not installed (oracle only)")
    rng = np.random.default_rng(1)
    for k, m in _masks(seed=2):
        for conn in (1, 2):
            min_size = 1 + k % 3
            ours, n = label(m, connectivity=conn, min_size=min_size)
            sk = measure.label(m, connectivity=conn)
            sizes = np.bincount(sk.ravel())
            sk[np.isin(sk, np.nonzero(sizes < min_size)[0])] = 0
            assert np.array_equal(ours, _canonical(sk)), (k, conn)
        if k % 10:
            continue
        inten = rng.normal(30, 5, m.shape)
        lab, _ = label(m, 2)
        mine = regionprops(lab, inten)
        theirs = measure.regionprops(lab, intensity_image=inten)
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs):
            assert a.label == b.label and a.area == b.area
            assert a.bbox == tuple(int(v) for v in b.bbox)
            assert np.allclose(a.centroid, b.centroid, atol=1e-12)
            assert a.max_intensity == pytest.approx(float(b.intensity_max))
            assert a.mean_intensity == pytest.approx(float(b.intensity_mean))
