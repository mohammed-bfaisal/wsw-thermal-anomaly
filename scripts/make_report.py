"""12.11 two-page report: docs/REPORT_E12.pdf (+ docs/REPORT_E12.md and figures). ~1 min.

    python scripts/make_report.py

Needs reports/e12/detection_limit.json (scripts/detection_limit.py). Re-runs the 12.7 evaluation (40 seeded scenes,
SIMULATED) for the ROC / PR curves, renders anomaly-map examples from the simulator (SIMULATED) and from the
committed golden twin dataset (TWIN), and writes both pages. Sources are never mixed in one number.
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermalanomaly.io.satsim_dataset import read_dataset  # noqa: E402
from thermalanomaly.metrics.evaluate import evaluate, make_scene_set  # noqa: E402
from thermalanomaly.pipeline import load_source  # noqa: E402
from thermalanomaly.thermal.detect import Detector, DetectorConfig  # noqa: E402

FIG = ROOT / "docs" / "figures"


def best_frame(rec, alt):
    det = Detector(DetectorConfig.from_dict({"alt_m": alt}), source=rec.source)
    best = None
    for i, (f, t) in enumerate(zip(rec.frames, rec.t)):
        r = det.process(f, t)
        if r.alarms and (best is None or len(r.regions) >= len(best[1].regions)):
            best = (i, r)
    return best


def anomaly_examples(path: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = load_source("synthetic", n_frames=8, seed=4)
    twin = read_dataset(ROOT / "data" / "golden_e12")
    rows = [("SIMULATED", sim, 40.0), ("TWIN", twin, 40.0)]
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.6))
    info = {}
    for k, (lab, rec, alt) in enumerate(rows):
        i, r = best_frame(rec, alt)
        info[lab] = {"frame": i, "regions": [g.reason for g in r.regions if g.cls != "normal"][:3]}
        im = ax[k, 0].imshow(r.excess_c, cmap="inferno", vmin=0, vmax=max(10.0, float(np.nanmax(r.excess_c))))
        fig.colorbar(im, ax=ax[k, 0], fraction=0.035, label="excess C")
        ax[k, 1].imshow(r.class_map, cmap="viridis", vmin=0, vmax=2)
        for g in r.regions:
            if g.cls != "normal":
                ax[k, 1].plot(g.centroid_rc[1], g.centroid_rc[0], "w+" if g.alarm else "wx", ms=8)
        ax[k, 0].set_title(f"{lab}: anomaly map (frame {i})", fontsize=8)
        ax[k, 1].set_title(f"{lab}: classes (teal warm/dry, yellow burning, + alarm)", fontsize=7)
        for a in ax[k]:
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return info


def roc_figure(ev: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = ev["curves"]
    lo, hi = ev["curves_ci95"]["recall"]
    fa_h = np.array(c["fa_per_frame"]) * 3600.0          # 1 s frames
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax[0].plot(fa_h, c["recall"], "o-", ms=3)
    ax[0].fill_between(fa_h, lo, hi, alpha=0.25, label="95 % CI (bootstrap over scenes)")
    ax[0].set_xscale("symlog", linthresh=10)
    ax[0].set_xlabel("false alarms per hour of flight")
    ax[0].set_ylabel("region recall")
    ax[0].set_title("ROC: z-score threshold sweep, all regions (SIMULATED)", fontsize=8)
    ax[0].legend(fontsize=6)
    ax[1].plot(c["recall"], c["precision"], "o-", ms=3)
    ax[1].set_xlabel("recall")
    ax[1].set_ylabel("precision")
    ax[1].set_title("precision-recall (SIMULATED)", fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def headline(dl: dict) -> list[dict]:
    rows = []
    for r in dl["table"]:
        if r["condition"] == "baseline" and r["excess_k"] in (100.0, 400.0, 700.0):
            rows.append(r)
    return rows


def area(v):
    return "not reached" if v is None or not math.isfinite(v) else f"{v:.2f}"


def main() -> int:
    dl = json.loads((ROOT / "reports" / "e12" / "detection_limit.json").read_text(encoding="utf-8"))
    # z-score sweep up to the scores of hot fires (excess / sigma reaches ~10^3), log-spaced
    ev = evaluate(make_scene_set(40, seed0=1000), {}, thresholds=np.geomspace(2.5, 3000, 40), n_boot=500)
    (ROOT / "reports" / "e12" / "evaluation.json").write_text(json.dumps(ev, indent=1, default=float))
    FIG.mkdir(parents=True, exist_ok=True)
    ex = anomaly_examples(FIG / "anomaly_examples.png")
    roc_figure(ev, FIG / "roc_pr.png")
    op, ci = ev["operating_point"], ev["ci95"]
    tw = json.loads((ROOT / "reports" / "e12" / "twin_sensitivity.json").read_text()) if \
        (ROOT / "reports" / "e12" / "twin_sensitivity.json").exists() else None
    prof = json.loads((ROOT / "reports" / "e12" / "fault_rehearsal.json").read_text()) if \
        (ROOT / "reports" / "e12" / "fault_rehearsal.json").exists() else None
    hl = headline(dl)
    sun = [r for r in dl["table"] if r["condition"] == "sun"]
    md = ["# E12 thermal anomaly detection - report (2 pages)", "",
          "**Honesty: no real MLX90640 flight data exist. Every number below is SIMULATED (this repo's frame "
          "simulator) or TWIN (satsim digital twin), labelled as such; real-field performance is NOT MEASURED until a "
          "real recording is supplied. The pipeline runs unchanged on a real recording "
          "(`thermalanomaly run --source npz:<real.npz>`, docs/HARDWARE_DAY_wsw-thermal-anomaly.md).**", "",
          "## Page 1 - what the detector does and how well (SIMULATED)", "",
          "Pipeline per 32 x 24 frame: clean (dead, stuck, stale-subpage and > 300 C saturated pixels), subpage offset "
          "removal, local background (median of clear pixels, LEDAPS-style grid option), excess thresholds with "
          "hysteresis, 8-connected components (tos2ca-style), overlap-linked persistence (min_olap 0.25), and three "
          "explainable classes (normal / warm_dry / burning_hotspot) with a reason string per region. An ALARM = "
          "burning class for 2 consecutive frames.", "",
          "![anomaly examples](figures/anomaly_examples.png)", "",
          f"Example reasons (SIMULATED frame {ex['SIMULATED']['frame']}): {'; '.join(ex['SIMULATED']['regions'])}. "
          f"(TWIN frame {ex['TWIN']['frame']}): {'; '.join(ex['TWIN']['regions'])}.", "",
          "| metric (40 seeded scenes, 40/50 m, 8-16 h, roofs, glint, 70 % with a 0.5-20 m^2 fire) | SIMULATED |",
          "|---|---|",
          f"| region precision [95 % CI] | {op['precision']:.3f} [{ci['precision'][1]:.3f}, {ci['precision'][2]:.3f}] |",
          f"| region recall [95 % CI] | {op['recall']:.3f} [{ci['recall'][1]:.3f}, {ci['recall'][2]:.3f}] |",
          f"| false alarms per hour of flight | {op['fa_per_hour']:.1f} |",
          f"| detection latency from fire onset (median) | {op['latency_s_median']} s (1 s frames at the 2 Hz subpage rate) |",
          f"| localisation error (median) | {op['loc_err_m_median']:.2f} m |",
          f"| fires never detected | {op['fires_never_detected']} |",
          "| detector time on this PC | 4.6 ms/frame median (Pi 5: NOT MEASURED) |", "",
          "![ROC and PR](figures/roc_pr.png)", "",
          "ROC / PR: every region of every frame scored by its peak z-score, no persistence (so recall here is per "
          "region-frame, while the table's recall counts alarms, which need 2 frames). On this scene set (fires of "
          "0.5-20 m^2) fires and warm structures separate completely; small fires are the hard case: page 2.", "",
          "## Page 2 - detection limits, robustness, limitations (SIMULATED / TWIN)", "",
          "![detection limit](figures/detection_limit.png)", "",
          "| altitude | flame excess | min burn area @90 % detection | @50 % | pixel area | FA / 10 min |",
          "|---|---|---|---|---|---|"]
    for r in hl:
        md.append(f"| {r['alt_m']:.0f} m | {r['excess_k']:.0f} K | {area(r['area90_m2'])} m^2 | {area(r['area50_m2'])} m^2 | "
                  f"{r['pixel_area_m2']:.2f} m^2 | {r['fa_per_10min']:.1f} |")
    md += ["", "SIMULATED, NETD 0.1 K at 1 Hz (datasheet), alarm within 4 frames; full table, motion / sun / noise / "
           "checkerboard degradation and the analytic emissivity sensitivity: docs/DETECTION_LIMIT.md. "
           "Sun-heated scenes: FA / 10 min " + ", ".join("%.0f m: %.1f" % (r["alt_m"], r["fa_per_10min"]) for r in sun[::2])
           + ".", ""]
    if tw:
        c = tw["per_profile_current"]
        md.append("TWIN (satsim e12 scenario, 4 noise profiles x 3 seeds; This result is from the digital twin; it has "
                  "not been measured on hardware): hot-fire F1 median/worst " +
                  ", ".join(f"{p} {v['f1']['median']:.2f}/{v['f1']['worst']:.2f}" for p, v in c.items()) +
                  "; thresholds chosen by the worst case (docs/TWIN_SENSITIVITY.md).")
    if prof:
        md.append("TWIN fault rehearsal: " + "; ".join(f"{r['fault']} {r['verdict']}" for r in prof["dataset_level"]
                                                       if r["fault"] != "none") + " (docs/FAULT_REHEARSAL.md).")
    md += ["", "**Limitations.** 32 x 24 pixels (1.3 x 1.05 m at 40 m): a fire smaller than a few percent of a pixel "
           "is invisible and positions are good to a fraction of a pixel only; the 300 C reading cap makes fire AREA "
           "a lower bound for hot fires (flame temperature unknown: 400-800 C changes the estimate x2.5); emissivity "
           "of paddy, stubble and roofs is assumed (a fire emissivity of 0.7 needs about 1.4x the area of a blackbody flame); sun-heated roofs and glints "
           "lasting several frames still alarm (thermal alone cannot tell; E13 adds RGB); no wind-driven fire spread "
           "or smoke model; real NETD, vignetting and fixed pattern of the actual unit are NOT MEASURED.", "",
           "**Data provenance.** SIMULATED: `thermalanomaly.sim.scenes` (seeded rice-field scenes, Stefan-Boltzmann "
           "sub-pixel mixing, MLX90640 artefacts). TWIN: satsim 1.0.0 `e12_thermal_field_fire` (golden dataset "
           "`data/golden_e12`, satsim commit in its dataset.json). NASA sources (oracles / ported ideas): "
           "tos2ca-fortracc-module, ROSCO gMET, LEDAPS (espa-surface-reflectance); see docs/NASA_PROVENANCE.yaml. "
           "REAL: none (NOT MEASURED).", ""]
    (ROOT / "docs" / "REPORT_E12.md").write_text("\n".join(md), encoding="utf-8")
    write_pdf(md, ROOT / "docs" / "REPORT_E12.pdf")
    print("wrote docs/REPORT_E12.md and docs/REPORT_E12.pdf")
    return 0


def write_pdf(md: list[str], path: Path):
    """Two A4 pages: text blocks and the figures in the order of the markdown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    split = md.index("## Page 2 - detection limits, robustness, limitations (SIMULATED / TWIN)")
    pages = [md[:split], md[split:]]
    with PdfPages(path) as pdf:
        for lines in pages:
            fig = plt.figure(figsize=(8.27, 11.69))
            y = 0.97
            for ln in lines:
                if ln.startswith("!["):
                    img = mpimg.imread(ROOT / "docs" / ln[ln.index("(") + 1:-1])
                    wfrac = 0.62
                    h = img.shape[0] / img.shape[1] * 8.27 / 11.69 * wfrac
                    ax = fig.add_axes([(1 - wfrac) / 2, y - h, wfrac, h])
                    ax.imshow(img)
                    ax.axis("off")
                    y -= h + 0.005
                    continue
                txt = ln.replace("**", "").replace("`", "").lstrip("#").strip()
                size, wrap = (11, 90) if ln.startswith("#") else (6.6, 150)
                if ln.startswith("|---"):
                    continue
                for w in (textwrap.wrap(txt, wrap) or [""]):
                    fig.text(0.05, y, w, fontsize=size, family="monospace" if ln.startswith("|") else None,
                             weight="bold" if ln.startswith("#") else None, va="top")
                    y -= 0.0125 if size < 8 else 0.02
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
