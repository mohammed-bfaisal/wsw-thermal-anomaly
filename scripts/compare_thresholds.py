"""12.6: compare fixed, robust-sigma and automatic (ROSCO gMET) thresholds on the simulator (SIMULATED).

    python scripts/compare_thresholds.py --scenes 40 --out reports/e12/threshold_comparison.json

Runs the same seeded scene set at two noise levels (datasheet NETD and 4x, the satsim "worst" scale) and writes a
JSON plus docs/THRESHOLD_COMPARISON.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermalanomaly.metrics.evaluate import evaluate, make_scene_set  # noqa: E402

MODES = {"fixed": {"threshold_mode": "fixed", "abs_high_c": 2.0, "abs_low_c": 1.0},
         "robust": {"threshold_mode": "robust"},
         "auto (ROSCO gMET)": {"threshold_mode": "auto"}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "reports" / "e12" / "threshold_comparison.json"))
    ap.add_argument("--doc", default=str(ROOT / "docs" / "THRESHOLD_COMPARISON.md"))
    a = ap.parse_args(argv)
    rows = []
    t0 = time.perf_counter()
    for scale in (1.0, 4.0):
        specs = make_scene_set(a.scenes, seed0=a.seed0, netd_scale=scale)
        for name, cfg in MODES.items():
            r = evaluate(specs, cfg, n_boot=300)
            op, ci = r["operating_point"], r["ci95"]
            rows.append({"mode": name, "netd_scale": scale, **{k: op[k] for k in
                         ("precision", "recall", "f1", "fa_per_hour", "latency_s_median", "fires_never_detected")},
                         "ci95": ci})
            print(f"netd x{scale:g} {name:18s} P {op['precision']:.3f} R {op['recall']:.3f} F1 {op['f1']:.3f} "
                  f"FA/h {op['fa_per_hour']:.0f}", flush=True)
    out = {"source": "SIMULATED", "label": "SIMULATED - synthetic scenes, not field data", "scenes": a.scenes,
           "seed0": a.seed0, "rows": rows, "wall_s": round(time.perf_counter() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    lines = ["# Threshold comparison (12.6) - SIMULATED", "",
             f"Command: `python scripts/compare_thresholds.py --scenes {a.scenes} --seed0 {a.seed0}`. "
             f"{a.scenes} seeded scenes (seeds {a.seed0}..{a.seed0 + a.scenes - 1}), 10 frames each, 40/50 m, "
             "time of day 8-16 h, roofs, glint, 70 % with a fire of 0.5-20 m^2 at 300-800 C. Detections = alarms "
             "(burning class for 2 consecutive frames). 95 % CIs by bootstrap over scenes.", "",
             "| NETD scale | mode | precision [95% CI] | recall [95% CI] | F1 | false alarms / h | median latency s |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        c = r["ci95"]
        lines.append(f"| x{r['netd_scale']:g} | {r['mode']} | {r['precision']:.3f} [{c['precision'][1]:.3f}, "
                     f"{c['precision'][2]:.3f}] | {r['recall']:.3f} [{c['recall'][1]:.3f}, {c['recall'][2]:.3f}] | "
                     f"{r['f1']:.3f} | {r['fa_per_hour']:.0f} | {r['latency_s_median']} |")
    lines += ["", "All numbers SIMULATED (our simulator); no real MLX90640 flight data exist (NOT MEASURED).", ""]
    Path(a.doc).write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
