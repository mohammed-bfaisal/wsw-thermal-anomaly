# NASA-INSPIRATION:
#   source:   nasa-jpl/tos2ca-fortracc-module@a607c89266249a9878aed571f8981ad430e9662e  src/fortracc_module/flow.py::TimeOrderedSequence._get_overlap_map (min_olap=0.25, connectivity=2); fortracc.py::FortraccRunner._get_overlap_map
#   licence:  Caltech BSD-3-style ("ALL RIGHTS RESERVED" header + redistribution terms) - method followed, no code copied
#   role:     PORTED-IDEA (and ORACLE in tests/oracle/test_tos2ca_oracle.py)
#   what we took:   link an event in frame k-1 to an event in frame k when their overlap covers at least min_olap = 0.25
#                   of the previous event's area (forward overlap fraction |prev & cur| / |prev|).
#   what we changed and why: we compute the overlap fraction directly from pixel sets; tos2ca's map double-counts when
#                   two events overlap in more than one disconnected piece (ROOT/tools/nasa_oracles ORACLE_FINDINGS,
#                   E12-TOS2CA-COMPONENTS). Optional 1-px dilation of the previous mask tolerates platform motion.
#   verified by:    tests/oracle/test_tos2ca_oracle.py::test_overlap_map_matches_tos2ca_single_piece,
#                   tests/oracle/test_track_reference.py
"""Temporal persistence by overlap linking (frame-to-frame), with persistence counts per track.

Self-contained (NumPy + SciPy) so it can be vendored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


def overlap_fraction(prev_mask: np.ndarray, cur_mask: np.ndarray) -> float:
    """|prev & cur| / |prev| (0 when prev is empty)."""
    p = np.asarray(prev_mask, bool)
    n = p.sum()
    return float(np.logical_and(p, cur_mask).sum() / n) if n else 0.0


def overlap_map(prev_labels: np.ndarray, cur_labels: np.ndarray, min_olap: float = 0.25,
                dilate_px: int = 0) -> dict[int, dict[int, float]]:
    """{prev_id: {cur_id: forward overlap fraction}} for pairs with fraction >= ``min_olap``."""
    out: dict[int, dict[int, float]] = {}
    struct = np.ones((3, 3), bool)
    for pid in np.unique(prev_labels):
        if pid == 0:
            continue
        p0 = prev_labels == pid
        pm = ndimage.binary_dilation(p0, struct, iterations=dilate_px) if dilate_px else p0
        for cid in np.unique(cur_labels[pm]):
            if cid == 0:
                continue
            # dilation only widens the search for motion; the fraction is relative to the previous event's own area
            f = min(1.0, float(np.logical_and(pm, cur_labels == cid).sum() / p0.sum()))
            if f >= min_olap:
                out.setdefault(int(pid), {})[int(cid)] = f
    return out


@dataclass
class Track:
    track_id: int
    first_t: float
    last_t: float
    frames: int = 1                     # consecutive frames observed (persistence)
    total: int = 1
    burn_frames: int = 0                # consecutive frames in which this track was burning-class
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (t, row, col)


class OverlapTracker:
    """Assign each region of the current frame to the best-overlapping track of the previous frame.

    A region continues a track when the forward overlap fraction >= ``min_olap``; the best match wins (each track
    continues at most once). Unmatched regions start new tracks; tracks not seen this frame are dropped
    (persistence = CONSECUTIVE frames, so a one-frame glint never reaches persistence 2).
    """

    def __init__(self, min_olap: float = 0.25, dilate_px: int = 1):
        self.min_olap, self.dilate_px = min_olap, dilate_px
        self.prev_labels: np.ndarray | None = None
        self.prev_ids: dict[int, int] = {}         # prev label -> track id
        self.tracks: dict[int, Track] = {}
        self._next = 1

    def reset(self) -> None:
        self.prev_labels, self.prev_ids, self.tracks = None, {}, {}

    def update(self, labels: np.ndarray, t: float, centroids: dict[int, tuple[float, float]] | None = None
               ) -> dict[int, Track]:
        """Returns {current label: Track}."""
        assign: dict[int, Track] = {}
        if self.prev_labels is not None and self.prev_ids:
            om = overlap_map(self.prev_labels, labels, self.min_olap, self.dilate_px)
            pairs = sorted(((f, p, c) for p, d in om.items() for c, f in d.items()), reverse=True)
            used_p: set[int] = set()
            for _f, p, c in pairs:
                if p in used_p or c in assign or p not in self.prev_ids:
                    continue
                tr = self.tracks[self.prev_ids[p]]
                tr.frames += 1
                tr.total += 1
                tr.last_t = t
                assign[c] = tr
                used_p.add(p)
        for c in np.unique(labels):
            c = int(c)
            if c == 0 or c in assign:
                continue
            tr = Track(self._next, t, t)
            self._next += 1
            assign[c] = tr
        for c, tr in assign.items():
            if centroids and c in centroids:
                tr.history.append((t, *centroids[c]))
        self.tracks = {tr.track_id: tr for tr in assign.values()}
        self.prev_ids = {c: tr.track_id for c, tr in assign.items()}
        self.prev_labels = labels.copy()
        return assign
