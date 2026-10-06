"""Detection-limit study (12.8, headline result; all numbers SIMULATED).

Monte Carlo over the frame simulator and the unchanged detector: probability that a fire of area A (m^2) burning
dT kelvin above the 30 C air temperature raises an ALARM (burning class, persistent for ``persist_frames``) within
``n_frames`` frames of onset, matched to the fire's true position (radiance-weighted centroid of the true fire
fraction, within ``max_dist_px``). Each trial draws a new scene (time of day, plot layout, artefact pattern) and a
random sub-pixel fire position, so the pixel phase (fire inside one pixel or split over four) is averaged over.

False alarms come from fire-free sequences of the same conditions; "<= 1 false alarm per 10 minutes" is checked
against that count (with its Poisson 95 % upper bound). Truth is used only for scoring, never by the detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..sim.scenes import SceneConfig, random_fire, simulate_sequence
from ..thermal.artefacts import ArtefactModel
from ..thermal.detect import Detector, DetectorConfig
from ..thermal.geometry import SensorModel

AIR_C = 30.0
LABEL = "SIMULATED - frame simulator + E12 detector; no real MLX90640 flight data (NOT MEASURED)"

# Study conditions. "baseline" = late morning, mild vibration; the others change ONE thing each.
CONDITIONS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "motion": {"vibration_m": 0.5, "velocity_mps": (5.0, 0.0)},          # wind gusts + 5 m/s ground speed
    "sun": {"hour": 13.0, "n_roofs": 2, "glint_prob": 0.2},             # sun-warmed plots, hot roofs, glint
    "netd_x4": {"netd_scale": 4.0},                                       # satsim "worst" noise scale
    "chess_x4": {"chess_sigma_c": 0.6},                                   # 4x subpage (checkerboard) offset
}


@dataclass
class StudyGrid:
    alts: tuple[float, ...] = (40.0, 50.0)
    areas_m2: tuple[float, ...] = tuple(float(v) for v in np.geomspace(0.002, 4.0, 14))
    excess_k: tuple[float, ...] = (50.0, 100.0, 200.0, 400.0, 700.0)
    trials: int = 24
    n_frames: int = 4
    fa_scenes: int = 40
    fa_frames: int = 15                      # 40 x 15 frames at 1 s = 10 minutes per condition and altitude
    extent_m: float = 80.0
    oversample: int = 4
    seed0: int = 12_000
    det_cfg: dict = field(default_factory=dict)


def scene_cfg(alt: float, seed: int, cond: str, fires=(), extent_m: float = 80.0, oversample: int = 4) -> SceneConfig:
    c = dict(CONDITIONS[cond])
    sensor = SensorModel(netd_1hz_k=0.1 * c.pop("netd_scale", 1.0))
    arte = None
    if "chess_sigma_c" in c:
        arte = ArtefactModel(netd_k=sensor.netd_k, chess_sigma_c=c.pop("chess_sigma_c"), seed=seed)
    kw = {"hour": 11.0, "vibration_m": 0.1, "n_roofs": 0, "glint_prob": 0.0, **c}
    return SceneConfig(alt_m=alt, seed=seed, air_c=AIR_C, fires=list(fires), sensor=sensor, artefacts=arte,
                       extent_m=extent_m, oversample=oversample, **kw)


def _truth_centroid(ff: np.ndarray):
    s = float(ff.sum())
    if s <= 0:
        return None
    r, c = np.indices(ff.shape)
    return float((r * ff).sum() / s), float((c * ff).sum() / s)


def run_trial(alt: float, area_m2: float | None, excess_k: float, seed: int, cond: str = "baseline",
              n_frames: int = 4, det_cfg: dict | None = None, extent_m: float = 80.0, oversample: int = 4,
              max_dist_px: float = 2.0) -> dict:
    """One sequence. ``area_m2=None`` = fire-free (false-alarm trial). Returns detected flag, latency, false alarms."""
    rng = np.random.default_rng(seed)
    probe = scene_cfg(alt, seed, cond, extent_m=extent_m, oversample=oversample)
    fires = []
    if area_m2 is not None:
        fires = [random_fire(rng, alt, area_m2, AIR_C + excess_k, sensor=probe.sensor, onset_s=-1e-6)]
    cfg = probe.with_(fires=fires)
    rec, _, scene = simulate_sequence(cfg, n_frames)
    det = Detector(DetectorConfig.from_dict({**(det_cfg or {}), "alt_m": alt}), source="SIMULATED")
    detected_at, fa = None, 0
    for i, (f, t) in enumerate(zip(rec.frames, rec.t)):
        res = det.process(f, t)
        tc = _truth_centroid(rec.truth_fire_fraction[i]) if area_m2 is not None else None
        for g in res.regions:
            if not g.alarm:
                continue
            if tc is not None and math.hypot(g.centroid_rc[0] - tc[0], g.centroid_rc[1] - tc[1]) <= max_dist_px:
                if detected_at is None:
                    detected_at = i
            else:
                fa += 1
    return {"detected": detected_at is not None, "latency_frames": detected_at, "false_alarms": fa,
            "frames": n_frames, "frame_period_s": cfg.sensor.frame_period_s}


def detection_probability(alt, areas, excess_k, cond, trials, seed0, **kw) -> np.ndarray:
    p = np.zeros(len(areas))
    for j, a in enumerate(areas):
        hits = sum(run_trial(alt, a, excess_k, seed0 + 1000 * j + k, cond, **kw)["detected"] for k in range(trials))
        p[j] = hits / trials
    return p


def false_alarm_rate(alt, cond, n_scenes, n_frames, seed0, **kw) -> dict:
    fa = frames = 0
    period = 1.0
    for k in range(n_scenes):
        r = run_trial(alt, None, 0.0, seed0 + k, cond, n_frames=n_frames, **kw)
        fa += r["false_alarms"]
        frames += r["frames"]
        period = r["frame_period_s"]
    minutes = frames * period / 60.0
    return {"false_alarms": fa, "minutes": minutes, "per_10min": 10.0 * fa / minutes,
            "per_10min_upper95": 10.0 * poisson_upper95(fa) / minutes}


def poisson_upper95(k: int) -> float:
    """One-sided 95 % upper bound of a Poisson mean given k events (chi-square relation, exact)."""
    from scipy.stats import chi2

    return float(chi2.ppf(0.95, 2 * (k + 1)) / 2.0)


def area_at_probability(areas, p, level: float) -> float:
    """Smallest area where the (monotone envelope of the) detection curve reaches ``level``; log interpolation.

    inf if never reached on the grid; the first grid area if already reached there (reported as an upper bound).
    """
    a = np.asarray(areas, float)
    q = np.maximum.accumulate(np.asarray(p, float))
    idx = np.nonzero(q >= level)[0]
    if idx.size == 0:
        return math.inf
    i = int(idx[0])
    if i == 0:
        return float(a[0])
    la, lb = math.log(a[i - 1]), math.log(a[i])
    w = (level - q[i - 1]) / (q[i] - q[i - 1])
    return float(math.exp(la + w * (lb - la)))
