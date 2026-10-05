"""12.9(b) overlap-link tracking vs a hand-written reference on toy sequences (pixel-set arithmetic, no NumPy
labelling): link when |prev & cur| / |prev| >= 0.25, best overlap first, each track continues at most once."""

import numpy as np

from thermalanomaly.thermal.components import label
from thermalanomaly.thermal.track import OverlapTracker


def ref_track(frames, min_olap=0.25):
    """Pure-Python reference. frames: list of lists of pixel sets. Returns per-frame list of (track_id, persistence)."""
    out, prev, nxt = [], [], 1
    for regs in frames:
        pairs = []
        for pi, (pset, _tid, _n) in enumerate(prev):
            for ci, cset in enumerate(regs):
                f = len(pset & cset) / len(pset)
                if f >= min_olap:
                    pairs.append((f, pi, ci))
        pairs.sort(reverse=True)
        assign, used = {}, set()
        for _f, pi, ci in pairs:
            if pi in used or ci in assign:
                continue
            assign[ci] = (prev[pi][1], prev[pi][2] + 1)
            used.add(pi)
        cur = []
        for ci, cset in enumerate(regs):
            if ci not in assign:
                assign[ci] = (nxt, 1)
                nxt += 1
            cur.append((cset, *assign[ci]))
        out.append([assign[ci] for ci in range(len(regs))])
        prev = cur
    return out


def _regions(mask):
    lab, n = label(mask, 2)
    return lab, [set(map(tuple, np.argwhere(lab == i))) for i in range(1, n + 1)]


def _toy_sequences(seed=0, n_seq=40, n_frames=8):
    rng = np.random.default_rng(seed)
    for _ in range(n_seq):
        seq = []
        blobs = [[rng.integers(2, 20), rng.integers(2, 28), rng.integers(1, 4)] for _ in range(rng.integers(1, 4))]
        for _f in range(n_frames):
            m = np.zeros((24, 32), bool)
            for b in blobs:
                if rng.random() < 0.85:                         # flicker: sometimes absent
                    m[b[0]:b[0] + b[2], b[1]:b[1] + b[2]] = True
                b[0] = int(np.clip(b[0] + rng.integers(-1, 2), 0, 21))
                b[1] = int(np.clip(b[1] + rng.integers(-1, 2), 0, 29))
            seq.append(m)
        yield seq


def test_tracker_matches_reference_on_toy_sequences():
    for k, seq in enumerate(_toy_sequences()):
        tr = OverlapTracker(min_olap=0.25, dilate_px=0)
        labs = [_regions(m) for m in seq]
        ref = ref_track([r for _, r in labs])
        id_map = {}
        for t, ((lab, _regs), want) in enumerate(zip(labs, ref)):
            got = tr.update(lab, float(t))
            for ci, (rid, pers) in enumerate(want):
                g = got[ci + 1]
                assert g.frames == pers, (k, t, ci)
                assert id_map.setdefault(rid, g.track_id) == g.track_id, (k, t, ci)   # same identity partition


def test_split_and_merge():
    a = np.zeros((24, 32), bool)
    a[5:9, 5:13] = True                                         # one 4 x 8 region
    b = np.zeros_like(a)
    b[5:9, 5:8] = True
    b[5:9, 10:13] = True                                        # splits into two 4 x 3 regions (37.5 % each)
    tr = OverlapTracker(0.25, 0)
    tr.update(label(a)[0], 0.0)
    got = tr.update(label(b)[0], 1.0)
    pers = sorted(g.frames for g in got.values())
    assert pers == [1, 2]                                       # only one piece continues the track
