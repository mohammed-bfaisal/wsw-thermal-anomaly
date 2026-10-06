"""Sub-pixel mixing: the apparent temperature of a pixel partly covered by fire.

Model (plan 12.3): a pixel with fire fraction f at temperature Tf over background Tb reads T_app with

    T_app^4 = f Tf^4 + (1 - f) Tb^4          (temperatures in kelvin)

i.e. the pixel sees the area-weighted Stefan-Boltzmann radiance. ASSUMPTIONS, stated: emissivity near 1 for both
fire and background (an optional emissivity per component scales its radiance, eps T^4); no atmospheric
attenuation over 40-50 m; no reflected sky radiance; uniform pixel response (no point-spread overlap between pixels;
the simulator can add one). The sensor then caps its reading at 300 deg C (MLX90640 range -40 .. 300 deg C):
apparent temperatures above that SATURATE at 300.

Sensitivity variant: the MLX90640 thermopile does not see all wavelengths; its window is roughly 8-14 um (ASSUMED
band; the datasheet gives no exact spectral response). ``mode="band"`` mixes Planck radiance integrated over
8-14 um instead of T^4. A hot fire contributes LESS in that band than T^4 suggests (Wien shift), so
Stefan-Boltzmann is the OPTIMISTIC case for detecting a small fire; the detection-limit study reports both.
Self-contained (NumPy only) so it can be vendored.
"""

from __future__ import annotations

import math

import numpy as np

K0 = 273.15
SENSOR_MAX_C = 300.0
SENSOR_MIN_C = -40.0
BAND_UM = (8.0, 14.0)
_H, _C, _KB = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def to_k(t_c):
    return np.asarray(t_c, float) + K0


def to_c(t_k):
    return np.asarray(t_k, float) - K0


# ----------------------------------------------------------------------------- radiance models
def _band_radiance(t_k, band_um=BAND_UM, n=400):
    """In-band Planck radiance (arbitrary units, monotonic in T) integrated over ``band_um``."""
    lam = np.linspace(band_um[0], band_um[1], n) * 1e-6
    t = np.atleast_1d(np.asarray(t_k, float))[..., None]
    with np.errstate(over="ignore"):
        b = (2 * _H * _C**2 / lam**5) / np.expm1(_H * _C / (lam * _KB * t))
    dl = lam[1] - lam[0]
    out = (b[..., 1:] + b[..., :-1]).sum(-1) * dl / 2.0
    return out.reshape(np.shape(t_k))


_BAND_T = np.linspace(150.0, 2500.0, 23501)         # kelvin grid, 0.1 K steps
_BAND_L = None


def _band_table():
    global _BAND_L
    if _BAND_L is None:
        _BAND_L = _band_radiance(_BAND_T)
    return _BAND_L


def _band_fwd(t_k):
    """In-band radiance by linear interpolation of a 0.1 K table (relative error < 1e-6 of the exact integral)."""
    t = np.asarray(t_k, float)
    if np.any((t < _BAND_T[0]) | (t > _BAND_T[-1])):
        return _band_radiance(t)
    return np.interp(t, _BAND_T, _band_table())


def _band_inverse(lrad):
    l = np.asarray(lrad, float)
    t = np.interp(l, _band_table(), _BAND_T)
    for _ in range(2):                                # Newton refinement against the same forward model
        d = (_band_fwd(t + 0.01) - _band_fwd(t - 0.01)) / 0.02
        t = t - (_band_fwd(t) - l) / d
    return t


def radiance(t_k, mode: str = "sb"):
    if mode == "sb":
        return np.asarray(t_k, float) ** 4
    if mode == "band":
        return _band_fwd(t_k)
    raise ValueError(f"unknown radiance mode {mode!r} (sb | band)")


def inverse_radiance(l, mode: str = "sb"):
    if mode == "sb":
        return np.asarray(l, float) ** 0.25
    if mode == "band":
        return _band_inverse(l)
    raise ValueError(f"unknown radiance mode {mode!r}")


# ----------------------------------------------------------------------------- mixing
def apparent_temperature_c(f, tf_c, tb_c, mode: str = "sb", eps_fire: float = 1.0, eps_bg: float = 1.0,
                           cap: bool = True):
    """Apparent pixel temperature (deg C) for fire fraction ``f`` (0..1) at ``tf_c`` over background ``tb_c``.

    Emissivities scale each component's radiance; the result is the blackbody-equivalent temperature the sensor
    reports (no emissivity correction). ``cap`` clips to the sensor range (saturation at 300 deg C).
    """
    f = np.clip(np.asarray(f, float), 0.0, 1.0)
    l = f * eps_fire * radiance(to_k(tf_c), mode) + (1.0 - f) * eps_bg * radiance(to_k(tb_c), mode)
    t = to_c(inverse_radiance(l, mode))
    return np.clip(t, SENSOR_MIN_C, SENSOR_MAX_C) if cap else t


def excess_c(f, tf_c, tb_c, mode: str = "sb", **kw):
    """Apparent temperature excess over the background (deg C), including saturation."""
    return apparent_temperature_c(f, tf_c, tb_c, mode, **kw) - np.asarray(tb_c, float)


def fraction_for_excess(dt_c, tf_c, tb_c, mode: str = "sb"):
    """Fire fraction that raises the pixel by ``dt_c`` over ``tb_c`` (inverse of the mixing model, no cap).

    Returns > 1 when even a fully covered pixel cannot reach the excess (fire not hot enough).
    """
    lb = radiance(to_k(tb_c), mode)
    lf = radiance(to_k(tf_c), mode)
    lt = radiance(to_k(np.asarray(tb_c, float) + np.asarray(dt_c, float)), mode)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(lf > lb, (lt - lb) / (lf - lb), np.inf)


def saturation_fraction(tf_c, tb_c, mode: str = "sb"):
    """Fire fraction above which the pixel reading saturates at 300 deg C (inf if the fire never saturates it)."""
    if np.all(np.asarray(tf_c) <= SENSOR_MAX_C):
        return np.inf
    return fraction_for_excess(SENSOR_MAX_C - np.asarray(tb_c, float), tf_c, tb_c, mode)


def min_detectable_area_m2(alt_m: float, tf_c: float, tb_c: float, threshold_excess_c: float,
                           pixel_area_m2: float | None = None, phase: str = "best", mode: str = "sb") -> float:
    """Smallest fire area (m^2) whose brightest pixel exceeds the background by ``threshold_excess_c``.

    ``phase="best"``: the fire sits inside one pixel. ``phase="worst"``: the fire sits on a pixel corner and is split
    equally over four pixels (each sees a quarter), so four times the area is needed. ``inf`` if never detectable.
    """
    if pixel_area_m2 is None:
        from ..thermal.geometry import pixel_area_m2 as _pa

        pixel_area_m2 = _pa(alt_m)
    f = float(fraction_for_excess(threshold_excess_c, tf_c, tb_c, mode))
    if not math.isfinite(f) or f > 1.0:
        return math.inf
    split = {"best": 1.0, "worst": 4.0}[phase]
    a = f * split * pixel_area_m2
    return a if a <= split * pixel_area_m2 else math.inf


def detection_limit_table(alts=(40.0, 50.0), flame_c=(300.0, 500.0, 800.0), bg_c=(25.0, 35.0),
                          threshold_excess_c=(1.0, 3.0, 5.0), mode: str = "sb") -> list[dict]:
    """Analytic minimum detectable area (best and worst sub-pixel phase) over a grid. Labelled SIMULATED/ANALYTIC."""
    from ..thermal.geometry import pixel_area_m2

    rows = []
    for alt in alts:
        pa = pixel_area_m2(alt)
        for tf in flame_c:
            for tb in bg_c:
                for thr in threshold_excess_c:
                    rows.append({
                        "alt_m": alt, "flame_c": tf, "background_c": tb, "threshold_excess_c": thr, "mode": mode,
                        "pixel_area_m2": round(pa, 3),
                        "fraction_needed": float(fraction_for_excess(thr, tf, tb, mode)),
                        "min_area_best_m2": min_detectable_area_m2(alt, tf, tb, thr, pa, "best", mode),
                        "min_area_worst_m2": min_detectable_area_m2(alt, tf, tb, thr, pa, "worst", mode),
                        "label": "SIMULATED (analytic mixing model, no noise model)",
                    })
    return rows
