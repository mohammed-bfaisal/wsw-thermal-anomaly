# NASA-INSPIRATION:
#   source:   nasa-jpl/tos2ca-fortracc-module@a607c89266249a9878aed571f8981ad430e9662e  src/fortracc_module/detectors.py::GreaterThanDetector, AnomalyDetector; objects.py::Scene; flow.py::_get_overlap_map
#   licence:  Caltech BSD-3-style ("ALL RIGHTS RESERVED" header + redistribution terms) - method followed, no code copied
#   role:     DESIGN-REFERENCE
#   what we took:   the chain "threshold a field against a baseline (absolute or anomaly-vs-std) -> connected components
#                   with connectivity 2 and min_size -> overlap linking between time steps (min_olap 0.25)".
#   what we changed and why: the baseline is a robust LOCAL background in one frame (median / LEDAPS-style grid) rather
#                   than a per-pixel temporal mean, because a drone moves; hysteresis on robust z-scores; rule-based
#                   classes with reasons. Also informed (CITED-ONLY) by NASA-DEVELOP/PHOENIX: anomaly = observation minus
#                   background baseline, and NASA-DEVELOP/METRIC: hot/cold reference pixels for calibration.
#   verified by:    tests/test_detect.py, tests/oracle/*
"""E12 detector: calibrate/clean -> local background -> thresholds with hysteresis -> 8-connected components ->
size filter -> region statistics -> temporal persistence (overlap linking) -> normal / warm_dry / burning_hotspot.

Every region carries a reason string, e.g. "excess 18.4 C over local background, 5 px, persists 4 frames".
Thresholds live in a config (``config/detector.yaml``; the same defaults are in ``DEFAULT_CONFIG`` so this module
works stand-alone when vendored). Self-contained (NumPy + SciPy; PyYAML only to read a YAML file).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from ..sim.subpixel import fraction_for_excess
from .autothresh import auto_excess_threshold
from .background import clean_frame, grid_background, median_background, robust_sigma
from .components import hysteresis_mask, regionprops
from .geometry import SensorModel, pixel_size_nadir_m, subpage_mask
from .track import OverlapTracker

CLASS_NAMES = ("normal", "warm_dry", "burning_hotspot")
K0 = 273.15


@dataclass
class DetectorConfig:
    # calibrate / clean
    emissivity: float = 1.0               # graybody correction of the whole frame (1.0 = none)
    valid_min_c: float = -39.9            # readings at the -40 C floor are treated as dead/stuck
    valid_max_c: float = 300.0
    hot_max_c: float = 1000.0             # readings in (valid_max_c, hot_max_c] are a saturated hot core: clipped
                                          # to valid_max_c and kept; above hot_max_c = bus garbage -> bad pixel
    stuck_frames: int = 8                 # a pixel repeating the identical value this many frames is stuck
    chess_correction: bool = True         # remove the per-frame offset between the two subpages
    chess_flag_c: float = 1.5             # |subpage offset| above this marks the frame DEGRADED (stale subpage)
    stale_subpage_frac: float = 0.9       # this fraction of a subpage bit-identical to the last frame = stale half
    # background
    background: str = "median"            # median | grid (LEDAPS-style clear-pixel statistics)
    window_px: int = 9
    grid_cell_px: int = 8
    # thresholds (hysteresis on robust z-score and absolute excess)
    threshold_mode: str = "robust"        # robust | fixed | auto (ROSCO gMET)
    z_high: float = 5.0
    z_low: float = 3.0
    abs_high_c: float = 2.0               # minimum excess for a seed pixel (also the fixed-mode high threshold)
    abs_low_c: float = 1.0
    sigma_floor_c: float = 0.15           # never trust a sigma below the sensor noise
    auto_gamma: float = 1.0
    # components
    connectivity: int = 2                 # 8-connectivity
    min_pixels: int = 2
    grow_frac: float = 0.1                # region core = pixels >= max(low threshold, grow_frac x region peak)
    assumed_flame_c: float = 600.0        # flame temperature used for the sub-pixel fire-area estimate
    # classes
    warm_excess_c: float = 3.0
    burn_excess_c: float = 16.0
    burn_abs_c: float = 80.0              # any pixel this hot is burning-class regardless of background
    burn_large_px: int = 12               # a region larger than this must ALSO read >= burn_abs_c to be burning
    # persistence
    persist_frames: int = 2               # a burning region raises an ALARM only after this many consecutive frames
    min_olap: float = 0.25
    link_dilate_px: int = 1
    # geometry (for square metres and metres)
    alt_m: float = 40.0
    fov_x_deg: float = 55.0
    fov_y_deg: float = 35.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> DetectorConfig:
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown detector config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DetectorConfig:
        import yaml

        doc = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict(doc.get("detector", doc))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = DetectorConfig().to_dict()


@dataclass
class Region:
    label: int
    track_id: int
    centroid_rc: tuple[float, float]
    centroid_m: tuple[float, float]       # (x east, y north) metres from the image centre, nadir model
    area_px: int
    area_m2: float
    max_excess_c: float
    mean_excess_c: float
    max_temp_c: float
    score: float                          # peak robust z-score (excess / sigma): the ROC sweep variable
    fire_area_m2_est: float               # radiance-equivalent fire area at assumed_flame_c (sub-pixel model)
    area_lower_bound: bool                # a pixel saturated at the 300 C cap: the estimate is only a lower bound
    compactness: float
    persistence: int
    cls: str
    alarm: bool
    reason: str
    bbox: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centroid_rc"] = [round(v, 3) for v in self.centroid_rc]
        d["centroid_m"] = [round(v, 3) for v in self.centroid_m]
        return d


@dataclass
class FrameResult:
    t: float
    regions: list[Region]
    excess_c: np.ndarray                  # anomaly map: frame minus local background (deg C)
    z: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    class_map: np.ndarray                 # 0 normal, 1 warm_dry, 2 burning_hotspot
    background_c: np.ndarray
    sigma_c: float
    thresholds_c: tuple[float, float]
    bad_pixels: np.ndarray
    chess_offset_c: float
    quality: str                          # OK | DEGRADED (<why>)
    latency_ms: float
    source: str = "UNKNOWN"
    flags: list[str] = field(default_factory=list)

    @property
    def alarms(self) -> list[Region]:
        return [r for r in self.regions if r.alarm]

    def summary(self) -> dict[str, Any]:
        return {"t": self.t, "source": self.source, "n_regions": len(self.regions), "n_alarms": len(self.alarms),
                "sigma_c": round(self.sigma_c, 3), "thresholds_c": [round(v, 3) for v in self.thresholds_c],
                "quality": self.quality, "latency_ms": round(self.latency_ms, 3),
                "regions": [r.to_dict() for r in self.regions]}


def split_cores(mask: np.ndarray, exc: np.ndarray, hi: float, lo: float, grow_frac: float,
                connectivity: int = 2, min_pixels: int = 1, merge_px: int = 12) -> np.ndarray:
    """Integer map: each hysteresis component split into its core (>= max(lo, grow_frac x peak)) and the remainder.

    Components smaller than ``min_pixels`` are dropped first (the PDF: tiny isolated patches are unrealistic); cores
    are always kept; remainder pieces of at most ``merge_px`` pixels that touch a core are merged back into it (the
    split only detaches LARGE warm structures such as a sunlit road from a fire, not the fire's own blur wings);
    other remainder pieces need ``min_pixels`` and a seed pixel (>= hi). 0 = background, then one id per piece.
    """
    from .components import STRUCT

    lab, n = ndimage.label(mask, structure=STRUCT[connectivity])
    out = np.zeros(mask.shape, int)
    nxt = 1
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() < min_pixels:
            continue
        if grow_frac <= 0:
            out[comp] = nxt
            nxt += 1
            continue
        peak = float(np.max(exc[comp]))
        core = comp & (exc >= max(lo, grow_frac * peak))
        cl, cn = ndimage.label(core, structure=STRUCT[connectivity])
        core_ids = {}
        for j in range(1, cn + 1):
            out[cl == j] = nxt
            core_ids[j] = nxt
            nxt += 1
        rl, rn = ndimage.label(comp & ~core, structure=STRUCT[connectivity])
        for j in range(1, rn + 1):
            pm = rl == j
            if pm.sum() <= merge_px:
                touch = cl[ndimage.binary_dilation(pm, STRUCT[2])]
                touch = touch[touch > 0]
                if touch.size:
                    out[pm] = core_ids[int(np.bincount(touch).argmax())]
                    continue
            if pm.sum() < min_pixels or not np.any(exc[pm] >= hi):
                continue
            out[pm] = nxt
            nxt += 1
    return out


def _relabel(pieces: np.ndarray, min_pixels: int) -> tuple[np.ndarray, int]:
    """Size-filter pieces and renumber 1..n in raster order of first pixel."""
    ids, first = np.unique(pieces.ravel(), return_index=True)
    sizes = np.bincount(pieces.ravel())
    order = [i for _, i in sorted(zip(first, ids)) if i != 0 and sizes[i] >= min_pixels]
    lut = np.zeros(pieces.max() + 1 if pieces.size else 1, int)
    for k, i in enumerate(order, start=1):
        lut[i] = k
    return lut[pieces], len(order)


def chess_offset(f: np.ndarray, bad: np.ndarray | None = None) -> float:
    """Offset of subpage-1 pixels relative to subpage-0 pixels (deg C), robust to scene structure.

    For a chess pattern every 4-neighbour of a pixel belongs to the other subpage, so d = f - mean(4 neighbours) is
    +c on subpage 1 and -c on subpage 0 where the scene is smooth; medians reject edges and hot spots.
    """
    nb = 0.25 * (f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:])
    d = f[1:-1, 1:-1] - nb
    m = subpage_mask(*f.shape)[1:-1, 1:-1]
    ok = np.isfinite(d)
    if bad is not None:
        from scipy import ndimage

        ok &= ~ndimage.binary_dilation(np.asarray(bad, bool), np.ones((3, 3), bool))[1:-1, 1:-1]
    if (ok & m).sum() < 10 or (ok & ~m).sum() < 10:
        return 0.0
    return float((np.median(d[ok & m]) - np.median(d[ok & ~m])) / 2.0)


class Detector:
    """Stateful per-sequence detector (temporal persistence, stuck-pixel memory)."""

    def __init__(self, config: DetectorConfig | dict | None = None, source: str = "UNKNOWN"):
        self.cfg = config if isinstance(config, DetectorConfig) else DetectorConfig.from_dict(config)
        self.source = source
        self.tracker = OverlapTracker(self.cfg.min_olap, self.cfg.link_dilate_px)
        self._last: np.ndarray | None = None
        self._same: np.ndarray | None = None
        s = SensorModel(fov_x_deg=self.cfg.fov_x_deg, fov_y_deg=self.cfg.fov_y_deg)
        self.px_m = pixel_size_nadir_m(self.cfg.alt_m, s)

    def reset(self) -> None:
        self.tracker.reset()
        self._last = self._same = None
        self._stale = None

    # ------------------------------------------------------------------ stages
    def _stuck(self, raw: np.ndarray) -> np.ndarray:
        if self._last is None or self._last.shape != raw.shape:
            self._same = np.zeros(raw.shape, int)
            self._same_now = np.zeros(raw.shape, bool)
        else:
            same = (raw == self._last) & np.isfinite(raw)
            self._same = np.where(same, self._same + 1, 0)
            self._same_now = same
        self._last = raw.copy()
        return self._same >= self.cfg.stuck_frames - 1

    def calibrate(self, raw: np.ndarray, bad: np.ndarray | None = None):
        c = self.cfg
        f = np.asarray(raw, float)
        stuck = self._stuck(f)
        badm = stuck if bad is None else (stuck | np.asarray(bad, bool))
        self._stale = None                              # stale (not refreshed) subpage: DEFECT-FIX 12.13
        sp = subpage_mask(*f.shape)
        for k, half in ((1, sp), (0, ~sp)):
            if self._same_now[half].mean() >= c.stale_subpage_frac:
                badm = badm | half
                self._stale = k
        over = np.isfinite(f) & (f > c.valid_max_c) & (f <= c.hot_max_c)
        if over.any():                                  # saturated fire core (DEFECT-FIX): keep it, at the cap
            f = np.where(over, c.valid_max_c, f)
        f, badm = clean_frame(f, badm, (c.valid_min_c, c.valid_max_c))
        if c.emissivity != 1.0:
            f = ((f + K0) ** 4 / c.emissivity) ** 0.25 - K0
        return f, badm

    def process(self, raw: np.ndarray, t: float = 0.0, bad: np.ndarray | None = None) -> FrameResult:
        c = self.cfg
        t0 = time.perf_counter()
        flags: list[str] = []
        f, badm = self.calibrate(raw, bad)
        if badm.any():
            flags.append(f"{int(badm.sum())} bad pixels interpolated")
        # chess (subpage) offset from 4-neighbour differences (+c on one subpage, -c on the other)
        chess = 0.0
        if c.chess_correction:
            chess = chess_offset(f, badm)
            m = subpage_mask(*f.shape)
            f = f - np.where(m, chess / 2.0, -chess / 2.0)
        # pass 1: background without exclusions; candidate hot pixels
        bg = median_background(f, c.window_px)
        res = f - bg
        sig = robust_sigma(res, ~badm, c.sigma_floor_c)
        cand = (res > max(c.z_low * sig, c.abs_low_c)) | badm
        quality = "OK"
        if self._stale is not None:
            quality = "DEGRADED (stale subpage: its pixels repeat the previous frame; interpolated from the other)"
        elif abs(chess) > c.chess_flag_c:
            quality = f"DEGRADED (subpage offset {chess:+.2f} C: stale or lost subpage)"
        # pass 2: background from clear pixels only
        if c.background == "grid":
            bg, _ = grid_background(f, ~cand, (c.grid_cell_px, c.grid_cell_px))
        elif c.background == "median":
            bg = median_background(f, c.window_px, exclude=cand)
        else:
            raise ValueError(f"unknown background method {c.background!r}")
        exc = f - bg
        sig = robust_sigma(exc, ~cand, c.sigma_floor_c)
        z = exc / sig
        if c.threshold_mode == "robust":
            hi, lo = max(c.z_high * sig, c.abs_high_c), max(c.z_low * sig, c.abs_low_c)
        elif c.threshold_mode == "fixed":
            hi, lo = c.abs_high_c, c.abs_low_c
        elif c.threshold_mode == "auto":
            hi = auto_excess_threshold(np.where(badm, 0.0, exc), c.auto_gamma, abs_min_excess_c=c.abs_high_c)
            lo = max(min(hi, max(c.z_low * sig, c.abs_low_c)), c.abs_low_c)
        else:
            raise ValueError(f"unknown threshold mode {c.threshold_mode!r}")
        valid = ~badm
        mask = hysteresis_mask((exc >= lo) & valid, (exc >= hi) & valid, c.connectivity)
        pieces = split_cores(mask, exc, hi, lo, c.grow_frac, c.connectivity, c.min_pixels, c.burn_large_px)
        labels, _ = _relabel(pieces, 1)
        props = regionprops(labels, exc)
        cents = {p.label: p.centroid for p in props}
        tracks = self.tracker.update(labels, t, cents)
        class_map = np.zeros(f.shape, np.int8)
        regions = []
        gx, gy = self.px_m
        rows, cols = f.shape
        for p in props:
            rr, cc = p.coords[:, 0], p.coords[:, 1]
            max_t = float(np.max(f[rr, cc]))
            pers = tracks[p.label].frames if p.label in tracks else 1
            large_cool = p.area > c.burn_large_px and max_t < c.burn_abs_c
            if max_t >= c.burn_abs_c or (p.max_intensity >= c.burn_excess_c and not large_cool):
                k = 2
            elif p.max_intensity >= c.warm_excess_c:
                k = 1
            else:
                k = 0
            tr = tracks.get(p.label)
            if tr is not None:
                tr.burn_frames = tr.burn_frames + 1 if k == 2 else 0
            burn_pers = tr.burn_frames if tr is not None else int(k == 2)
            alarm = k == 2 and burn_pers >= c.persist_frames and quality == "OK"
            why = (f"excess {p.max_intensity:.1f} C over local background, {p.area} px, persists {pers} frame"
                   f"{'s' if pers != 1 else ''}")
            if k == 2:
                why += f", burning-class {burn_pers} frame{'s' if burn_pers != 1 else ''}"
            if k == 2 and not alarm:
                why += (" (not yet an alarm: needs " + str(c.persist_frames) + " frames)") if quality == "OK" \
                    else " (frame degraded: no alarm)"
            if max_t >= c.burn_abs_c and p.max_intensity < c.burn_excess_c:
                why += f"; reads {max_t:.0f} C absolute"
            if large_cool and p.max_intensity >= c.burn_excess_c:
                why += (f"; large ({p.area} px) but only {max_t:.0f} C: sun-heated surface, a fire this size would "
                        f"read >= {c.burn_abs_c:.0f} C")
            cy, cx = p.centroid
            sup = ndimage.binary_dilation(labels == p.label, np.ones((3, 3), bool)) &                 ((labels == 0) | (labels == p.label)) & ~badm
            ffrac = fraction_for_excess(np.maximum(exc[sup], 0.0), c.assumed_flame_c, bg[sup])
            fire_area = float(np.sum(np.clip(ffrac, 0.0, 1.0))) * gx * gy
            saturated = bool(np.any(f[sup] >= c.valid_max_c - 0.5))
            regions.append(Region(
                label=p.label, track_id=tracks[p.label].track_id if p.label in tracks else -1,
                centroid_rc=(cy, cx), centroid_m=((cx - (cols - 1) / 2) * gx, ((rows - 1) / 2 - cy) * gy),
                area_px=p.area, area_m2=p.area * gx * gy, max_excess_c=p.max_intensity,
                mean_excess_c=p.mean_intensity, max_temp_c=max_t,
                score=float(p.max_intensity / sig), fire_area_m2_est=fire_area, area_lower_bound=saturated,
                compactness=p.compactness, persistence=pers,
                cls=CLASS_NAMES[k], alarm=alarm, reason=why, bbox=p.bbox))
            class_map[rr, cc] = k
        lat = (time.perf_counter() - t0) * 1000.0
        exc_out = exc.copy()
        exc_out[badm] = np.nan
        return FrameResult(t=t, regions=regions, excess_c=exc_out, z=z, mask=labels > 0, labels=labels,
                           class_map=class_map, background_c=bg, sigma_c=sig, thresholds_c=(hi, lo), bad_pixels=badm,
                           chess_offset_c=chess, quality=quality, latency_ms=lat, source=self.source, flags=flags)

    def run(self, frames, times=None) -> list[FrameResult]:
        times = np.arange(len(frames), dtype=float) if times is None else times
        return [self.process(fr, float(t)) for fr, t in zip(frames, times)]


def detect(frame: np.ndarray, config: DetectorConfig | dict | None = None) -> FrameResult:
    """Single-frame convenience (no temporal persistence beyond this frame)."""
    return Detector(config).process(frame, 0.0)


def load_config(path: str | Path | None = None) -> DetectorConfig:
    if path is None:
        return DetectorConfig()
    return DetectorConfig.from_yaml(path)

