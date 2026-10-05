"""MLX90640 sensor model and ground footprint (Experiment 12).

Sensor: Melexis MLX90640, 32 x 24 thermopile pixels. Two lens variants: BAB 55 x 35 deg (the one in the WSW PDF)
and BAA 110 x 75 deg. Refresh rates 0.5, 1, 2, 4, 8, 16, 32, 64 Hz (control register 0x800D bits 7..9; a full frame
is two chess-pattern subpages, so the full-frame rate is half the subpage rate). Reading range -40 .. 300 deg C.
Noise: the datasheet quotes NETD 0.1 K RMS at 1 Hz refresh (typical). We ASSUME white noise that grows with the
square root of the refresh rate (integration time halves per doubling); this scaling is stated, not measured.

Ground footprint (pinhole model, flat ground): pixel edges are uniform in tan-space, edge_k = tan(FOV/2) (2k/N - 1).
At nadir a pixel spans h * 2 tan(FOV/2) / N on the ground: 1.30 x 1.05 m at 40 m and 1.63 x 1.31 m at 50 m for the
55 x 35 deg lens (the PDF rounds these to 1.3 x 1.0 m and 1.6 x 1.3 m). Off-nadir (pitch about the image x axis,
roll about the image y axis) the ground position of an edge is h tan(tilt + atan(edge)), and the perpendicular
dimension stretches by the slant factor 1 / cos(tilt + atan(edge)). Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

ROWS, COLS = 24, 32
REFRESH_RATES_HZ = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
RANGE_C = (-40.0, 300.0)
FOV_VARIANTS_DEG = {"BAB": (55.0, 35.0), "BAA": (110.0, 75.0)}


@dataclass(frozen=True)
class SensorModel:
    """MLX90640 parameters. ``fov_x_deg`` spans the 32 columns, ``fov_y_deg`` the 24 rows."""

    fov_x_deg: float = 55.0
    fov_y_deg: float = 35.0
    cols: int = COLS
    rows: int = ROWS
    refresh_hz: float = 2.0
    netd_1hz_k: float = 0.1
    range_c: tuple[float, float] = RANGE_C

    @classmethod
    def variant(cls, name: str = "BAB", **kw) -> SensorModel:
        fx, fy = FOV_VARIANTS_DEG[name.upper()]
        return cls(fov_x_deg=fx, fov_y_deg=fy, **kw)

    def with_(self, **kw) -> SensorModel:
        return replace(self, **kw)

    @property
    def netd_k(self) -> float:
        """Per-frame noise RMS at the configured refresh rate (sqrt scaling ASSUMED from the 1 Hz datasheet value)."""
        return netd_at_rate(self.netd_1hz_k, self.refresh_hz)

    @property
    def frame_period_s(self) -> float:
        """Time between full frames (two subpages) at the configured refresh rate."""
        return 2.0 / self.refresh_hz if self.refresh_hz > 0 else math.inf

    def ifov_rad(self) -> tuple[float, float]:
        """Mean angular size of one pixel (x, y) in radians."""
        return math.radians(self.fov_x_deg) / self.cols, math.radians(self.fov_y_deg) / self.rows


def netd_at_rate(netd_1hz_k: float, refresh_hz: float) -> float:
    if refresh_hz not in REFRESH_RATES_HZ:
        raise ValueError(f"MLX90640 refresh rate must be one of {REFRESH_RATES_HZ}, got {refresh_hz}")
    return float(netd_1hz_k * math.sqrt(refresh_hz / 1.0))


def _edges_tan(fov_deg: float, n: int) -> np.ndarray:
    return math.tan(math.radians(fov_deg) / 2.0) * (2.0 * np.arange(n + 1) / n - 1.0)


def pixel_size_nadir_m(alt_m: float, sensor: SensorModel | None = None) -> tuple[float, float]:
    """Mean ground size (x across the 32 columns, y across the 24 rows) of one pixel at nadir, metres."""
    s = sensor or SensorModel()
    gx = 2.0 * alt_m * math.tan(math.radians(s.fov_x_deg) / 2.0) / s.cols
    gy = 2.0 * alt_m * math.tan(math.radians(s.fov_y_deg) / 2.0) / s.rows
    return gx, gy


def frame_footprint_m(alt_m: float, sensor: SensorModel | None = None) -> tuple[float, float]:
    """Ground size of the whole frame at nadir (x, y) metres."""
    s = sensor or SensorModel()
    return (2.0 * alt_m * math.tan(math.radians(s.fov_x_deg) / 2.0),
            2.0 * alt_m * math.tan(math.radians(s.fov_y_deg) / 2.0))


def pixel_edges_ground_m(alt_m: float, sensor: SensorModel | None = None, pitch_deg: float = 0.0,
                         roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Ground coordinates of the pixel edges: (x_edges (cols+1,), y_edges (rows+1,)) metres from the nadir point.

    ``roll_deg`` tilts the view across the columns (x), ``pitch_deg`` across the rows (y). Separable small-tilt model.
    """
    s = sensor or SensorModel()
    ex = np.arctan(_edges_tan(s.fov_x_deg, s.cols)) + math.radians(roll_deg)
    ey = np.arctan(_edges_tan(s.fov_y_deg, s.rows)) + math.radians(pitch_deg)
    if np.any(np.abs(ex) >= math.pi / 2) or np.any(np.abs(ey) >= math.pi / 2):
        raise ValueError("view reaches the horizon; reduce tilt")
    return alt_m * np.tan(ex), alt_m * np.tan(ey)


def pixel_footprints_m(alt_m: float, sensor: SensorModel | None = None, pitch_deg: float = 0.0,
                       roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel ground size (wx (rows, cols), wy (rows, cols)) metres, including the slant stretch off nadir."""
    s = sensor or SensorModel()
    xe, ye = pixel_edges_ground_m(alt_m, s, pitch_deg, roll_deg)
    tx, ty = _edges_tan(s.fov_x_deg, s.cols), _edges_tan(s.fov_y_deg, s.rows)
    ax = np.arctan(0.5 * (tx[1:] + tx[:-1])) + math.radians(roll_deg)    # view angle of each column centre
    ay = np.arctan(0.5 * (ty[1:] + ty[:-1])) + math.radians(pitch_deg)   # view angle of each row centre
    wx = np.diff(xe)[None, :] / np.cos(ay)[:, None]     # x width, stretched by the slant range along y
    wy = np.diff(ye)[:, None] / np.cos(ax)[None, :]     # y width, stretched by the slant range along x
    return wx, wy


def pixel_area_m2(alt_m: float, sensor: SensorModel | None = None) -> float:
    gx, gy = pixel_size_nadir_m(alt_m, sensor)
    return gx * gy


def pixels_for_area(area_m2: float, alt_m: float, sensor: SensorModel | None = None) -> float:
    """Expected number of pixels a region of ``area_m2`` covers at nadir (fractional)."""
    return float(area_m2) / pixel_area_m2(alt_m, sensor)


def min_full_pixels(area_m2: float, alt_m: float, sensor: SensorModel | None = None) -> int:
    """Guaranteed number of pixels FULLY covered by a square region of ``area_m2`` at any sub-pixel position.

    An interval of length L pixels always contains at least max(0, floor(L) - 1) whole pixels (worst phase).
    """
    gx, gy = pixel_size_nadir_m(alt_m, sensor)
    side = math.sqrt(max(area_m2, 0.0))
    nx = max(0, math.floor(side / gx + 1e-12) - 1)
    ny = max(0, math.floor(side / gy + 1e-12) - 1)
    return nx * ny


def min_area_for_full_pixels(n: int, alt_m: float, sensor: SensorModel | None = None) -> float:
    """Smallest square area (m^2) that FULLY covers at least ``n`` pixels at any sub-pixel position."""
    if n <= 0:
        return 0.0
    gx, gy = pixel_size_nadir_m(alt_m, sensor)
    k = math.ceil(math.sqrt(n))       # a k x k block of whole pixels at the worst phase needs side (k + 1) pixels
    side = (k + 1) * max(gx, gy)      # square region (same model as min_full_pixels)
    return side * side


def subpage_mask(rows: int = ROWS, cols: int = COLS, mode: str = "chess") -> np.ndarray:
    """Boolean mask of subpage-1 pixels: chess pattern ((row + col) odd) or interleaved (odd rows)."""
    r, c = np.mgrid[:rows, :cols]
    if mode == "chess":
        return ((r + c) % 2) == 1
    if mode == "interleaved":
        return (r % 2) == 1
    raise ValueError(f"unknown reading pattern {mode!r}")
