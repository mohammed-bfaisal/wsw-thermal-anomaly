"""12.9(a,b) ORACLE: nasa-jpl/tos2ca-fortracc-module imported read-only from ROOT/nasa_repos (Caltech BSD-3-style
terms: used as an oracle only, nothing copied). Skips with a reason when the clone or scikit-image is absent.

Also reproduces ORACLE_FINDINGS E12-TOS2CA-COMPONENTS: tos2ca's overlap map double-counts two-piece overlaps, so
our tracker computes |prev & cur| / |prev| directly (docs/ORACLE_FINDINGS.md).
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from thermalanomaly.thermal.components import label
from thermalanomaly.thermal.track import overlap_map

SRC = Path(__file__).resolve().parents[3] / "nasa_repos" / "nasa-jpl" / "tos2ca-fortracc-module" / "src"


@pytest.fixture(scope="module")
def tos2ca():
    if not (SRC / "fortracc_module" / "objects.py").exists():
        pytest.skip(f"tos2ca-fortracc-module not cloned at {SRC}")
    pytest.importorskip("skimage", reason="scikit-image not installed (tos2ca needs it)")
    sys.dont_write_bytecode = True             # leave no files in nasa_repos
    sys.path.insert(0, str(SRC))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from fortracc_module.fortracc import FortraccRunner
            from fortracc_module.objects import Scene
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tos2ca import failed: {e!r}")
    finally:
        sys.path.remove(str(SRC))
    return SimpleNamespace(Scene=Scene, Runner=FortraccRunner)


def _partition(labels, none):
    return sorted(tuple(np.flatnonzero(labels == v)) for v in np.unique(labels) if v != none)


def test_components_match_tos2ca_scene(tos2ca):
    rng = np.random.default_rng(13)
    for k in range(200):
        m = rng.random((24, 32)) < rng.uniform(0.2, 0.7)
        for conn in (1, 2):
            ms = 1 + k % 4
            sc = tos2ca.Scene(m, timestamp="t", connectivity=conn, min_size=ms)
            ours, _ = label(m, conn, ms)
            assert _partition(sc.labels, "None") == _partition(ours, 0), (k, conn)


def _blob(cy, cx, r, shape=(24, 32)):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def test_overlap_map_matches_tos2ca_single_piece(tos2ca):
    rng = np.random.default_rng(4)
    for _ in range(50):
        prev = _blob(rng.uniform(5, 18), rng.uniform(5, 12), rng.uniform(2, 4)) | \
            _blob(rng.uniform(5, 18), rng.uniform(20, 27), rng.uniform(1.5, 3))
        cur = np.roll(np.roll(prev, int(rng.integers(-2, 3)), 0), int(rng.integers(-2, 3)), 1)
        ps, cs = tos2ca.Scene(prev, timestamp="p"), tos2ca.Scene(cur, timestamp="c")
        om = tos2ca.Runner._get_overlap_map(SimpleNamespace(connectivity=2, min_olap=0.25), ps, cs)
        ref = {int(p.split(".")[1]): {int(c.split(".")[1]): v["overlap"] for c, v in d.items()}
               for p, d in om.items() if p.startswith("p.")}
        ref = {p: d for p, d in ref.items() if d}
        mine = overlap_map(label(prev, 2)[0], label(cur, 2)[0], min_olap=0.25)
        assert mine.keys() == ref.keys()
        for p in ref:
            assert mine[p].keys() == ref[p].keys()
            for c in ref[p]:
                assert mine[p][c] == pytest.approx(ref[p][c], abs=1e-12)


def test_two_piece_overlap_discrepancy_reproduced(tos2ca):
    yy, xx = np.mgrid[:24, :32]
    r2 = (yy - 12) ** 2 + (xx - 16) ** 2
    ring = (r2 <= 10 ** 2) & (r2 >= 7 ** 2)
    bar = (np.abs(yy - 12) <= 1) & (np.abs(xx - 16) <= 11)
    ref = (ring & bar).sum() / ring.sum()
    ps, cs = tos2ca.Scene(ring, timestamp="p"), tos2ca.Scene(bar, timestamp="c")
    om = tos2ca.Runner._get_overlap_map(SimpleNamespace(connectivity=2, min_olap=0.0), ps, cs)
    assert om["p.1"]["c.1"]["overlap"] != pytest.approx(ref)            # tos2ca: double-counted denominator
    assert overlap_map(label(ring)[0], label(bar)[0], 0.0)[1][1] == pytest.approx(ref)   # ours: exact
