"""Synthetic rice-field thermal scenes and MLX90640 frame sequences at 40-50 m (all output SIMULATED).

Ground model (metres, x east / y north, nadir point of the first frame at the origin):
* rectangular field plots (rice fields are bunded rectangles, 15-45 m) with a land-cover class each: wet paddy,
  dry/warm stubble, bare soil; plus a road strip and water channels along some plot edges;
* class temperatures follow time of day: T_air(h) plus a solar term scaled by sin(pi (h - 6) / 12) (zero at night),
  per class (wet paddy and water stay near or below air temperature through evaporation, soil and road heat up);
* a smooth large-scale gradient and spatially correlated speckle (Gaussian-filtered noise);
* false-positive sources: hot metal roofs (static, 45-70 C, a few metres) and sun glint (small, very bright, present
  only in single frames at random);
* fires: disks, Gaussian heat blobs or polygons at flame temperature with onset time, growth and flicker.
Each pixel integrates radiance over its footprint (``oversample`` x ``oversample`` samples, sub-pixel mixing of
``sim.subpixel``), an optional Gaussian point-spread (ASSUMED 0.35 px; the MLX90640 optics blur neighbouring
pixels), then the artefact model (noise, chess subpage offset, fixed pattern, dead pixels, vignetting, saturation).
The two subpages of a frame are rendered at different times, so platform motion and vibration produce the chess
artefact. Deterministic: everything derives from ``SceneConfig.seed``.
Self-contained (NumPy + SciPy) so it can be vendored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from ..io.container import FrameRecording
from ..thermal.artefacts import ArtefactModel, combine_subpages
from ..thermal.geometry import SensorModel, pixel_size_nadir_m
from .subpixel import K0, SENSOR_MAX_C, SENSOR_MIN_C, inverse_radiance, radiance

CLASSES = {0: "wet_paddy", 1: "dry_stubble", 2: "bare_soil", 3: "road", 4: "water_channel", 5: "metal_roof"}
# offset over air temperature (C) and solar gain (C at full sun); ASSUMED typical values, not measured
CLASS_THERMAL = {0: (-1.5, 3.0), 1: (0.5, 9.0), 2: (0.0, 12.0), 3: (0.5, 16.0), 4: (-3.0, 1.0), 5: (0.0, 30.0)}
CLASS_EMISSIVITY = {0: 0.98, 1: 0.95, 2: 0.94, 3: 0.95, 4: 0.98, 5: 0.30}


@dataclass
class Fire:
    x_m: float
    y_m: float
    radius_m: float = 1.0               # disk radius; Gaussian sigma for shape="gaussian"
    temp_c: float = 500.0               # flame / burning-stubble temperature
    shape: str = "disk"                 # disk | gaussian | polygon
    polygon_m: list[tuple[float, float]] | None = None
    onset_s: float = 0.0
    growth_m_per_s: float = 0.0
    flicker_frac: float = 0.08          # per-frame relative temperature flicker of a real fire

    @property
    def area_m2(self) -> float:
        if self.shape == "polygon" and self.polygon_m:
            p = np.asarray(self.polygon_m, float)
            return float(0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1))))
        return math.pi * self.radius_m**2


@dataclass
class SceneConfig:
    alt_m: float = 40.0
    seed: int = 0
    hour: float = 11.0                  # local solar time (sun effects)
    air_c: float = 30.0
    plot_size_m: tuple[float, float] = (15.0, 45.0)
    class_probs: tuple[float, float, float] = (0.6, 0.25, 0.15)   # wet paddy, dry stubble, bare soil
    road: bool = True
    channels: bool = True
    gradient_c_per_100m: float = 1.5
    speckle_c: float = 0.6
    speckle_scale_m: float = 1.5
    n_roofs: int = 0
    roof_temp_c: tuple[float, float] = (45.0, 70.0)
    glint_prob: float = 0.0             # probability that a frame contains one sun glint
    glint_temp_c: float = 140.0
    fires: list[Fire] = field(default_factory=list)
    velocity_mps: tuple[float, float] = (0.0, 0.0)
    vibration_m: float = 0.0            # RMS random displacement of the view per subpage (wind / vibration)
    yaw_deg: float = 0.0
    oversample: int = 6
    psf_sigma_px: float = 0.35
    mode: str = "sb"                    # sb | band (see sim.subpixel)
    sensor: SensorModel = field(default_factory=SensorModel)
    artefacts: ArtefactModel | None = None
    extent_m: float = 160.0             # side of the square ground model
    ground_res_m: float = 0.25

    def with_(self, **kw) -> SceneConfig:
        return replace(self, **kw)


def sun_factor(hour: float) -> float:
    return max(0.0, math.sin(math.pi * (hour - 6.0) / 12.0)) if 6.0 <= hour <= 18.0 else 0.0


class RiceFieldScene:
    """A ground model plus a sensor; ``render`` gives ideal frames, ``measure`` adds the artefacts."""

    def __init__(self, cfg: SceneConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        n = int(round(cfg.extent_m / cfg.ground_res_m))
        self.n = n
        self.x0 = -cfg.extent_m / 2.0
        self.cls = np.zeros((n, n), np.int8)            # [iy, ix]
        self._build_plots()
        self.temp_c = self._class_temperatures()
        self.roofs: list[tuple[float, float, float, float]] = []
        self._add_roofs()
        if cfg.artefacts is None:
            self.artefacts = ArtefactModel(netd_k=cfg.sensor.netd_k, seed=cfg.seed)
        else:
            self.artefacts = cfg.artefacts
        # graybody background: eps R(T) + (1 - eps) R(T_sky); sky ASSUMED 20 C below air (clear sky is colder still,
        # so low-emissivity metal roofs read cooler than their surface temperature, as in real thermal images)
        self.eps = np.array([CLASS_EMISSIVITY[k] for k in range(len(CLASS_EMISSIVITY))])[self.cls]
        self.l_bg = (self.eps * radiance(self.temp_c + K0, cfg.mode)
                     + (1 - self.eps) * radiance(cfg.air_c - 20.0 + K0, cfg.mode))
        gx, gy = pixel_size_nadir_m(cfg.alt_m, cfg.sensor)
        self.px_m = (gx, gy)

    # ------------------------------------------------------------------ ground model
    def _idx(self, v_m):
        return np.clip(((np.asarray(v_m) - self.x0) / self.cfg.ground_res_m).astype(int), 0, self.n - 1)

    def _build_plots(self):
        c, r, n = self.cfg, self.rng, self.n
        res = c.ground_res_m
        edges_x = [0]
        while edges_x[-1] < n:
            edges_x.append(edges_x[-1] + int(r.uniform(*c.plot_size_m) / res))
        edges_y = [0]
        while edges_y[-1] < n:
            edges_y.append(edges_y[-1] + int(r.uniform(*c.plot_size_m) / res))
        p = np.asarray(c.class_probs, float) / np.sum(c.class_probs)
        for i in range(len(edges_y) - 1):
            for j in range(len(edges_x) - 1):
                self.cls[edges_y[i]:edges_y[i + 1], edges_x[j]:edges_x[j + 1]] = r.choice(3, p=p)
        if c.channels:
            w = max(1, int(1.0 / res))
            for e in edges_x[1:-1:2]:
                self.cls[:, e:e + w] = 4
        if c.road:
            w = max(1, int(4.0 / res))
            y = int(r.uniform(0.15, 0.85) * n)
            self.cls[y:y + w, :] = 3

    def _class_temperatures(self):
        c, sf = self.cfg, sun_factor(self.cfg.hour)
        t = np.zeros(self.cls.shape)
        for k, (off, gain) in CLASS_THERMAL.items():
            t[self.cls == k] = c.air_c + off + gain * sf
        yy, xx = np.mgrid[: self.n, : self.n] * c.ground_res_m
        ang = self.rng.uniform(0, 2 * math.pi)
        t += c.gradient_c_per_100m / 100.0 * (np.cos(ang) * xx + np.sin(ang) * yy)
        if c.speckle_c > 0:
            sp = ndimage.gaussian_filter(self.rng.normal(0, 1, t.shape), c.speckle_scale_m / c.ground_res_m)
            sp /= sp.std() + 1e-12
            t += c.speckle_c * sp
        return t

    def _add_roofs(self):
        c = self.cfg
        for _ in range(c.n_roofs):
            x, y = self.rng.uniform(-c.extent_m / 4, c.extent_m / 4, 2)
            w, h = self.rng.uniform(3, 7), self.rng.uniform(3, 6)
            tr = self.rng.uniform(*c.roof_temp_c)
            ix0, ix1 = self._idx(x - w / 2), self._idx(x + w / 2)
            iy0, iy1 = self._idx(y - h / 2), self._idx(y + h / 2)
            self.cls[iy0:iy1 + 1, ix0:ix1 + 1] = 5
            self.temp_c[iy0:iy1 + 1, ix0:ix1 + 1] = tr
            self.roofs.append((x, y, w, h))

    # ------------------------------------------------------------------ geometry of a view
    def sample_points(self, cx: float, cy: float, yaw_deg: float = 0.0):
        """Ground (x, y) of the oversampled sub-pixel centres: arrays (rows, cols, k, k)."""
        s, k = self.cfg.sensor, self.cfg.oversample
        gx, gy = self.px_m
        u = (np.arange(s.cols * k) + 0.5) / k - s.cols / 2.0          # pixel units, image x (columns)
        v = (s.rows / 2.0) - (np.arange(s.rows * k) + 0.5) / k         # image y up (row 0 at the top)
        X, Y = np.meshgrid(u * gx, v * gy)
        a = math.radians(yaw_deg)
        xr = cx + X * math.cos(a) - Y * math.sin(a)
        yr = cy + X * math.sin(a) + Y * math.cos(a)
        sh = (s.rows, k, s.cols, k)
        return xr.reshape(sh).transpose(0, 2, 1, 3), yr.reshape(sh).transpose(0, 2, 1, 3)

    def fire_coverage(self, x, y, t: float, rng: np.random.Generator | None = None):
        """(coverage 0..1, fire temperature C) at ground points for all fires active at time ``t``."""
        cov = np.zeros(x.shape)
        tf = np.full(x.shape, -np.inf)
        res = self.cfg.ground_res_m
        for f in self.cfg.fires:
            if t < f.onset_s:
                continue
            r = f.radius_m + f.growth_m_per_s * (t - f.onset_s)
            temp = f.temp_c
            if rng is not None and f.flicker_frac:
                temp = f.temp_c * (1.0 + f.flicker_frac * rng.standard_normal())
            if f.shape == "disk":
                d = np.hypot(x - f.x_m, y - f.y_m)
                c = np.clip((r - d) / res + 0.5, 0.0, 1.0)              # anti-aliased edge
            elif f.shape == "gaussian":
                d2 = (x - f.x_m) ** 2 + (y - f.y_m) ** 2
                c = np.exp(-0.5 * d2 / max(r, 1e-6) ** 2)
            elif f.shape == "polygon":
                c = _points_in_polygon(x, y, np.asarray(f.polygon_m, float)).astype(float)
            else:
                raise ValueError(f"unknown fire shape {f.shape!r}")
            tf = np.where(c > 0, np.maximum(tf, temp), tf)
            cov = np.maximum(cov, c)
        return cov, tf

    def render(self, t: float, cx: float = 0.0, cy: float = 0.0, yaw_deg: float | None = None,
               rng: np.random.Generator | None = None, glint: tuple[float, float] | None = None):
        """Ideal apparent temperature (rows, cols) C and the true fire fraction (rows, cols)."""
        c = self.cfg
        x, y = self.sample_points(cx, cy, c.yaw_deg if yaw_deg is None else yaw_deg)
        ix, iy = self._idx(x), self._idx(y)
        l = self.l_bg[iy, ix]
        cov, tf = self.fire_coverage(x, y, t, rng)
        if np.any(cov > 0):
            lf = radiance(np.where(np.isfinite(tf), tf, 0.0) + K0, c.mode)
            l = (1 - cov) * l + cov * lf
        if glint is not None:
            gm = np.hypot(x - glint[0], y - glint[1]) < 0.6
            l = np.where(gm, radiance(c.glint_temp_c + K0, c.mode), l)
        lp = l.mean(axis=(2, 3))
        if c.psf_sigma_px > 0:
            lp = ndimage.gaussian_filter(lp, c.psf_sigma_px, mode="nearest")
        t_app = np.asarray(inverse_radiance(lp, c.mode), float) - K0
        return np.clip(t_app, SENSOR_MIN_C, SENSOR_MAX_C), cov.mean(axis=(2, 3))

    def view_center(self, t: float):
        vx, vy = self.cfg.velocity_mps
        return vx * t, vy * t

    def measure(self, t: float, rng: np.random.Generator):
        """One measured full frame at time ``t``: (frame C, fire fraction truth, info dict)."""
        c = self.cfg
        half = c.sensor.frame_period_s / 2.0
        glint = None
        if c.glint_prob and rng.random() < c.glint_prob:
            cx, cy = self.view_center(t)
            fx, fy = self.px_m[0] * c.sensor.cols, self.px_m[1] * c.sensor.rows
            glint = (cx + rng.uniform(-0.4, 0.4) * fx, cy + rng.uniform(-0.4, 0.4) * fy)
        subs, fracs = [], []
        for k in (0, 1):
            ts = t + k * half
            cx, cy = self.view_center(ts)
            if c.vibration_m:
                cx, cy = cx + rng.normal(0, c.vibration_m), cy + rng.normal(0, c.vibration_m)
            img, ff = self.render(ts, cx, cy, rng=rng, glint=glint)
            subs.append(img)
            fracs.append(ff)
        ideal = combine_subpages(subs[0], subs[1], self.artefacts.reading_pattern)
        frac = combine_subpages(fracs[0], fracs[1], self.artefacts.reading_pattern)
        meas = self.artefacts.apply(ideal, rng, t_ref_c=c.air_c)
        return meas, frac, {"glint": glint, "center_m": self.view_center(t)}


def _points_in_polygon(x, y, poly):
    """Even-odd rule point-in-polygon for arrays of points."""
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-300) + x1
        inside ^= cond & (x < xin)
    return inside


def make_scene(cfg: SceneConfig) -> RiceFieldScene:
    return RiceFieldScene(cfg)


def simulate_sequence(cfg: SceneConfig, n_frames: int, t0: float = 0.0, noise_seed: int | None = None):
    """A SIMULATED FrameRecording (truth fire fraction attached) plus per-frame info (glints, view centres)."""
    scene = make_scene(cfg)
    rng = np.random.default_rng(cfg.seed * 1_000_003 + 17 if noise_seed is None else noise_seed)
    dt = cfg.sensor.frame_period_s
    frames, fracs, ts, infos = [], [], [], []
    for i in range(n_frames):
        t = t0 + i * dt
        m, f, info = scene.measure(t, rng)
        frames.append(m)
        fracs.append(f)
        ts.append(t)
        infos.append(info)
    pose = np.array([[*inf["center_m"], cfg.alt_m, 0.0, 0.0, cfg.yaw_deg, 1.0] for inf in infos])
    meta = {"source": "SIMULATED", "generator": "thermalanomaly.sim.scenes", "seed": cfg.seed, "alt_m": cfg.alt_m,
            "hour": cfg.hour, "fires": [vars(f) for f in cfg.fires], "n_roofs": cfg.n_roofs,
            "glint_prob": cfg.glint_prob, "mode": cfg.mode, "netd_k": scene.artefacts.netd_k,
            "refresh_hz": cfg.sensor.refresh_hz, "pixel_m": list(scene.px_m),
            "label": "SIMULATED - synthetic rice-field scene; not a field measurement"}
    rec = FrameRecording(frames=np.array(frames), t=np.array(ts), meta=meta, pose=pose,
                         ambient_c=np.full(n_frames, cfg.air_c), truth_fire_fraction=np.array(fracs))
    return rec, infos, scene


def random_fire(rng: np.random.Generator, alt_m: float, area_m2: float, temp_c: float, margin_px: float = 4.0,
                sensor: SensorModel | None = None, **kw) -> Fire:
    """A disk fire of ``area_m2`` at a random sub-pixel position inside the frame (``margin_px`` from the edges)."""
    s = sensor or SensorModel()
    gx, gy = pixel_size_nadir_m(alt_m, s)
    x = rng.uniform(-(s.cols / 2 - margin_px), s.cols / 2 - margin_px) * gx
    y = rng.uniform(-(s.rows / 2 - margin_px), s.rows / 2 - margin_px) * gy
    return Fire(x, y, radius_m=math.sqrt(area_m2 / math.pi), temp_c=temp_c, **kw)


def world_to_pixel(x_m: float, y_m: float, alt_m: float, center=(0.0, 0.0), yaw_deg: float = 0.0,
                   sensor: SensorModel | None = None) -> tuple[float, float]:
    """(row, col) in pixel units (continuous, 0..rows/cols) of a ground point; inverse of ``sample_points``."""
    s = sensor or SensorModel()
    gx, gy = pixel_size_nadir_m(alt_m, s)
    a = math.radians(yaw_deg)
    dx, dy = x_m - center[0], y_m - center[1]
    X = dx * math.cos(a) + dy * math.sin(a)
    Y = -dx * math.sin(a) + dy * math.cos(a)
    col = X / gx + s.cols / 2.0 - 0.5
    row = s.rows / 2.0 - Y / gy - 0.5
    return row, col
