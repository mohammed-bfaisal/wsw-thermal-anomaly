"""12.8 detection-limit study (headline result; SIMULATED). Long run: start it in the background.

    python scripts/detection_limit.py                 # full grid, ~10 min on the dev PC
    python scripts/detection_limit.py --quick         # small grid for a smoke run (~30 s)

Writes reports/e12/detection_limit.json, docs/figures/detection_limit.png and docs/DETECTION_LIMIT.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermalanomaly.metrics.detlimit import (  # noqa: E402
    AIR_C,
    CONDITIONS,
    LABEL,
    StudyGrid,
    area_at_probability,
    detection_probability,
    false_alarm_rate,
)
from thermalanomaly.sim.subpixel import excess_c  # noqa: E402
from thermalanomaly.thermal.detect import DetectorConfig  # noqa: E402
from thermalanomaly.thermal.geometry import pixel_area_m2  # noqa: E402

DEG_EXCESS = (200.0, 400.0)       # flame excess rows used for the one-factor degradation conditions


def fraction_for(excess_target_c, tf_c, tb_c, eps_fire=1.0, mode="sb"):
    """Fire fraction giving ``excess_target_c`` apparent excess (bisection; nan if unreachable)."""
    lo, hi = 0.0, 1.0
    if excess_c(1.0, tf_c, tb_c, mode, eps_fire=eps_fire) < excess_target_c:
        return math.nan
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if excess_c(mid, tf_c, tb_c, mode, eps_fire=eps_fire) >= excess_target_c:
            hi = mid
        else:
            lo = mid
    return hi


def analytic_sensitivity(burn_excess_c: float) -> list[dict]:
    rows = []
    for alt in (40.0, 50.0):
        pa = pixel_area_m2(alt)
        for dk in (100.0, 400.0):
            for eps in (1.0, 0.9, 0.7):
                for mode in ("sb", "band"):
                    f = fraction_for(burn_excess_c, AIR_C + dk, AIR_C, eps, mode)
                    rows.append({"alt_m": alt, "excess_k": dk, "eps_fire": eps, "mode": mode,
                                 "fraction": f, "area_best_m2": f * pa, "area_worst_m2": 4 * f * pa})
    return rows


def plot(res, grid, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(grid.alts), figsize=(5.2 * len(grid.alts), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, alt in zip(axes, grid.alts):
        p = np.array(res["baseline"][str(alt)]["p"])            # [excess, area]
        a = np.array(grid.areas_m2)
        e = np.array(grid.excess_k)
        im = ax.pcolormesh(a, e, p, shading="nearest", cmap="viridis", vmin=0, vmax=1)
        cs = ax.contour(a, e, p, levels=[0.5, 0.9], colors=["w", "r"], linewidths=[1.2, 1.6])
        ax.clabel(cs, fmt={0.5: "50 %", 0.9: "90 %"}, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("fire area (m$^2$)")
        ax.set_title(f"{alt:.0f} m AGL, NETD 0.1 K @1 Hz (SIMULATED)", fontsize=9)
    axes[0].set_ylabel("flame temperature excess over 30 C air (K)")
    fig.colorbar(im, ax=list(axes), label="P(alarm within 4 frames)")
    fig.suptitle("E12 detection probability - SIMULATED (frame simulator + detector), not field data", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fmt_area(v):
    return "not reached" if not math.isfinite(v) else f"{v:.3g}"


def write_doc(out, grid, path: Path, cmd: str):
    L = ["# Detection-limit study (12.8) - SIMULATED", "",
         f"Command: `{cmd}` (seed0 {grid.seed0}; wall time {out['wall_s']} s). {LABEL}.", "",
         "Method: Monte Carlo over the frame simulator and the unchanged detector (`config/detector.yaml` defaults). "
         f"For each fire area and flame excess, {grid.trials} trials, each a new scene (plot layout, artefact "
         "pattern) and a random sub-pixel fire position (pixel phase averaged over). Detection = an ALARM (burning "
         f"class, persistent {out['persist_frames']} frames) within {grid.n_frames} frames (1 s each at 2 Hz), "
         f"matched within 2 px of the fire. False alarms: {grid.fa_scenes} fire-free sequences x {grid.fa_frames} "
         "frames = 10 min per condition and altitude; Poisson 95 % upper bound given.", "",
         "![detection probability](figures/detection_limit.png)", "",
         "## Minimum detectable burn area at 90 % detection (and 50 %)", "",
         "| alt m | condition | flame excess K | area @50 % m^2 | area @90 % m^2 | pixel area m^2 | FA / 10 min "
         "(95 % upper) | <= 1 FA / 10 min |", "|---|---|---|---|---|---|---|---|"]
    for row in out["table"]:
        ok = "yes" if row["fa_per_10min"] <= 1.0 else "NO"
        L.append(f"| {row['alt_m']:.0f} | {row['condition']} | {row['excess_k']:.0f} | {fmt_area(row['area50_m2'])} "
                 f"| {fmt_area(row['area90_m2'])} | {row['pixel_area_m2']:.2f} | {row['fa_per_10min']:.2f} "
                 f"({row['fa_upper95_10min']:.2f}) | {ok} |")
    base = {(r["alt_m"], r["excess_k"]): r for r in out["table"] if r["condition"] == "baseline"}
    L += ["", "## Headline (baseline, SIMULATED)", ""]
    for alt in grid.alts:
        parts = [f"{ek:.0f} K: {fmt_area(base[(alt, ek)]['area90_m2'])}" + (" m^2" if math.isfinite(
                 base[(alt, ek)]["area90_m2"]) else "") for ek in grid.excess_k
                 if (alt, ek) in base]
        L.append(f"- {alt:.0f} m (pixel {pixel_area_m2(alt):.2f} m^2): minimum burn area at 90 % detection by flame "
                 f"excess - {'; '.join(parts)}; false alarms "
                 f"{next(r for r in out['table'] if r['condition'] == 'baseline' and r['alt_m'] == alt)['fa_per_10min']:.1f}"
                 " per 10 min.")
    old12 = ROOT / "reports" / "e12" / "detection_limit_burn12.json"
    if old12.exists():
        o = json.loads(old12.read_text(encoding="utf-8"))
        ob = {(r["alt_m"], r["condition"], r["excess_k"]): r for r in o["table"]}
        L += ["", "## Sensitivity to the burning threshold (burn_excess_c 12 C, the pre-12.13 default, vs 16 C)", "",
              "| alt m | condition | flame excess K | area @90 % (12 C) | area @90 % (16 C) | FA / 10 min (12 C) | "
              "FA / 10 min (16 C) |", "|---|---|---|---|---|---|---|"]
        for r in out["table"]:
            k = (r["alt_m"], r["condition"], r["excess_k"])
            if k in ob:
                L.append(f"| {r['alt_m']:.0f} | {r['condition']} | {r['excess_k']:.0f} | {fmt_area(ob[k]['area90_m2'])} | "
                         f"{fmt_area(r['area90_m2'])} | {ob[k]['fa_per_10min']:.1f} | {r['fa_per_10min']:.1f} |")
        diffs = [abs(x - y) for c in out["results"] for alt in out["results"][c] if c in o["results"]
                 for ra, rb in zip(out["results"][c][alt]["p"], o["results"][c][alt]["p"]) for x, y in zip(ra, rb)]
        nd = sum(v > 0 for v in diffs)
        moved = sum(1 for r in out["table"] if (r["alt_m"], r["condition"], r["excess_k"]) in ob
                    and fmt_area(r["area90_m2"]) != fmt_area(ob[(r["alt_m"], r["condition"], r["excess_k"])]["area90_m2"]))
        L += ["", f"Same seeds for both runs: {nd} of {len(diffs)} detection-probability cells differ (max "
              f"{max(diffs):.2f}); {moved} of the 90 % crossings in the table move."]
    L += ["", f"Statistical resolution: {grid.trials} trials per cell, so a detection probability has a binomial "
          "standard error of up to 10 percentage points; differences of one grid step in the 90 % area between "
          "conditions (e.g. netd_x4 vs baseline) are within that noise. The motion and sun rows are not.", ""]
    L += ["", "Areas are interpolated in log area on the grid "
          f"{grid.areas_m2[0]:.3g}..{grid.areas_m2[-1]:.3g} m^2 ({len(grid.areas_m2)} points); a value equal to the "
          "first grid point means 'at most this'.", "",
          "## Degradation (one factor at a time)", "",
          "- `motion`: vibration 0.5 m RMS per subpage + 5 m/s ground speed (wind gusts / platform motion blur).",
          "- `sun`: 13 h solar time, two sun-heated metal roofs, 20 % of frames with a sun glint.",
          "- `netd_x4`: sensor noise x4 (satsim's `worst` profile scale).",
          "- `chess_x4`: subpage (checkerboard) offset x4 (0.6 C RMS).", "",
          "## Analytic sensitivity (mixing model, no noise): fraction / area needed for the 12 C burning excess", "",
          "| alt m | flame excess K | fire emissivity | model | fraction | area best phase m^2 | area worst phase "
          "(4-pixel corner) m^2 |", "|---|---|---|---|---|---|---|"]
    for r in out["analytic"]:
        L.append(f"| {r['alt_m']:.0f} | {r['excess_k']:.0f} | {r['eps_fire']} | {r['mode']} | {r['fraction']:.4f} | "
                 f"{r['area_best_m2']:.4f} | {r['area_worst_m2']:.4f} |")
    L += ["", "Saturation (300 C reading cap) does not limit DETECTION (a saturated pixel is far above every "
          "threshold); it limits AREA estimation (lower bound only; see 12.7). Emissivity 0.7 needs ~1.4x the "
          "area of a blackbody flame; the 8-14 um band model needs more area than Stefan-Boltzmann for hot flames "
          "because the band captures a smaller share of the flame's radiance.", "",
          "All numbers SIMULATED. No real MLX90640 flight data exist: real-field detection limits are NOT MEASURED.",
          ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--doc-only", action="store_true", help="re-write figure + doc from the existing JSON")
    ap.add_argument("--out", default=str(ROOT / "reports" / "e12" / "detection_limit.json"))
    ap.add_argument("--fig", default=str(ROOT / "docs" / "figures" / "detection_limit.png"))
    ap.add_argument("--doc", default=str(ROOT / "docs" / "DETECTION_LIMIT.md"))
    a = ap.parse_args(argv)
    if a.doc_only:
        out = json.loads(Path(a.out).read_text(encoding="utf-8"))
        g = StudyGrid(**{k: tuple(v) if isinstance(v, list) else v for k, v in out["grid"].items()})
        plot(out["results"], g, Path(a.fig))
        write_doc(out, g, Path(a.doc), "python scripts/detection_limit.py")
        return 0
    grid = StudyGrid()
    if a.quick:
        grid = StudyGrid(areas_m2=(0.005, 0.05, 0.5, 2.0), excess_k=(100.0, 400.0), trials=4, fa_scenes=3,
                         fa_frames=5)
    kw = {"n_frames": grid.n_frames, "extent_m": grid.extent_m, "oversample": grid.oversample}
    t0 = time.perf_counter()
    res: dict = {}
    table = []
    for cond in CONDITIONS:
        res[cond] = {}
        excess = grid.excess_k if cond == "baseline" else tuple(e for e in DEG_EXCESS if e in grid.excess_k) or \
            (grid.excess_k[-1],)
        for alt in grid.alts:
            fa = false_alarm_rate(alt, cond, grid.fa_scenes, grid.fa_frames, grid.seed0 + 900_000, extent_m=grid.extent_m,
                                  oversample=grid.oversample)
            ps = []
            for ek in excess:
                p = detection_probability(alt, grid.areas_m2, ek, cond, grid.trials, grid.seed0 + int(ek) * 100, **kw)
                ps.append(p.tolist())
                table.append({"alt_m": alt, "condition": cond, "excess_k": ek,
                              "area50_m2": area_at_probability(grid.areas_m2, p, 0.5),
                              "area90_m2": area_at_probability(grid.areas_m2, p, 0.9),
                              "pixel_area_m2": pixel_area_m2(alt), "fa_per_10min": fa["per_10min"],
                              "fa_upper95_10min": fa["per_10min_upper95"]})
                print(f"{cond:9s} {alt:.0f} m dT {ek:.0f} K  P={np.round(p, 2).tolist()}  FA/10min {fa['per_10min']:.2f}"
                      f"  t={time.perf_counter() - t0:.0f}s", flush=True)
            res[cond][str(alt)] = {"excess_k": list(excess), "p": ps, "false_alarms": fa}
    burn = DetectorConfig().burn_excess_c
    out = {"source": "SIMULATED", "label": LABEL, "grid": {k: v for k, v in vars(grid).items()},
           "conditions": {k: {kk: list(vv) if isinstance(vv, tuple) else vv for kk, vv in v.items()}
                          for k, v in CONDITIONS.items()},
           "persist_frames": DetectorConfig().persist_frames, "results": res, "table": table,
           "analytic": analytic_sensitivity(burn), "wall_s": round(time.perf_counter() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    if not a.quick:
        plot(res, grid, Path(a.fig))
        write_doc(out, grid, Path(a.doc), "python scripts/detection_limit.py")
    print(f"done in {out['wall_s']} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
