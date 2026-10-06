"""12.13 / Appendix T8: fault rehearsal with satsim's E12 fault catalogue (TWIN, in-process, event clock).
Long run (~2 min): start it in the background.

    python scripts/fault_rehearsal.py

For each fault: record e12_thermal_field_fire with the fault injected (satsim scenario `faults:`), run the unchanged
detector, and check the catalogue's expected application response. Writes reports/e12/fault_rehearsal.json and
docs/FAULT_REHEARSAL.md. The I2C-level faults (bus_nack, thermal_stuck) are also exercised through the unchanged
Adafruit driver on an in-process twin (scripts' second part).
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermalanomaly.twin_study import (  # noqa: E402
    TWIN_SENTENCE,
    detect_dataset,
    record_dataset,
    score_dataset,
    write_json,
)

GLINT = {"row": 2, "col": 2, "size": 2, "temp_c": 140.0}
FAULTS = [   # (name, satsim fault entry, expected response from satsim's catalogue)
    ("none", None, "baseline"),
    ("thermal_noise", {"kind": "thermal_noise", "at": 5, "duration": 8, "params": {"factor": 10.0}},
     "NETD rises; temporal noise visible"),
    ("thermal_subpage_loss", {"kind": "thermal_subpage_loss", "at": 5, "duration": 8, "params": {"subpage": 1}},
     "stale chessboard half detected, not called a hot spot"),
    ("thermal_stuck_pixels", {"kind": "thermal_stuck_pixels", "at": 3, "duration": 12,
                              "params": {"pixels": 12, "temp_c": -40.0}}, "dead/stuck pixels masked"),
    ("thermal_sun_glint_1s", {"kind": "thermal_sun_glint", "at": 6, "duration": 1, "params": GLINT},
     "no fire alarm on one frame of a static glint"),
    ("thermal_sun_glint_6s", {"kind": "thermal_sun_glint", "at": 6, "duration": 6, "params": GLINT},
     "(beyond the catalogue) a glint lasting several frames"),
    ("thermal_stuck", {"kind": "thermal_stuck", "at": 6, "duration": 5}, "driver times out cleanly"),
]


def glint_alarms(results) -> int:
    r0, c0, sz = GLINT["row"], GLINT["col"], GLINT["size"]
    n = 0
    for res in results:
        for g in res.alarms:
            r, c = g.centroid_rc
            if r0 - 2 <= r <= r0 + sz + 1 and c0 - 2 <= c <= c0 + sz + 1:
                n += 1
    return n


def dataset_part(cache: Path) -> list[dict]:
    rows = []
    for name, fault, expected in FAULTS:
        d = cache / f"fault_{name}"
        row = {"fault": name, "expected": expected, "level": "dataset (in-process twin, event clock)"}
        try:
            if not (d / "thermal.npz").exists():
                record_dataset(d, seed=121, duration_s=20.0, faults=[fault] if fault else None)
            rec, results = detect_dataset(d)
            s = score_dataset(d)
            row.update(frames=len(rec), crashed=False, degraded_frames=s["degraded_frames"],
                       max_bad_pixels=s["max_bad_pixels"], hot_fire_alarm_recall=s["hot_fire_alarm_recall"],
                       false_alarms=s["false_alarms"], glint_alarms=glint_alarms(results),
                       max_frame_gap_s=float(np.max(np.diff(rec.t))) if len(rec) > 1 else None,
                       sigma_max_c=float(max(r.sigma_c for r in results)))
        except Exception as e:  # noqa: BLE001 - the rehearsal reports, it does not stop
            row.update(crashed=True, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-800:])
        rows.append(row)
        print(row, flush=True)
    return rows


def verdict(row: dict, base: dict) -> str:
    if row.get("crashed"):
        return "FAIL (crash)"
    f = row["fault"]
    if f == "none":
        return "baseline"
    if f == "thermal_noise":
        return "PASS" if row["false_alarms"] == 0 and row["sigma_max_c"] > base["sigma_max_c"] else \
            f"DEGRADED ({row['false_alarms']} false alarms)"
    if f == "thermal_subpage_loss":
        return "PASS" if row["degraded_frames"] > 0 and row["false_alarms"] == 0 else \
            ("NOT DETECTED (no DEGRADED frame)" if row["degraded_frames"] == 0 else "FALSE ALARM")
    if f == "thermal_stuck_pixels":
        return "PASS" if row["max_bad_pixels"] >= 10 and row["false_alarms"] == 0 else \
            f"PARTIAL ({row['max_bad_pixels']} px masked)"
    if f == "thermal_sun_glint_1s":
        return "PASS" if row["glint_alarms"] == 0 else f"FAIL ({row['glint_alarms']} glint alarms)"
    if f == "thermal_sun_glint_6s":
        return "EXPECTED LIMITATION (alarm)" if row["glint_alarms"] else "no alarm"
    if f == "thermal_stuck":
        return "PASS" if row["max_frame_gap_s"] and row["max_frame_gap_s"] > 1.5 else "no gap seen"
    return "?"


def i2c_part() -> list[dict]:
    """bus_nack and thermal_stuck through the unchanged Adafruit driver on an in-process twin."""
    rows = []
    try:
        from satsim.assembly import build_twin
        from satsim.core.config import TwinConfig
        from satsim.core.control import execute

        from thermalanomaly.io.satsim_io import close_thermal, open_thermal
    except Exception as e:  # noqa: BLE001
        return [{"fault": "i2c", "skipped": f"cannot build an in-process twin: {type(e).__name__}: {e}"}]
    for kind, params in (("none", {}), ("bus_nack", {"prob": 0.3}), ("thermal_stuck", {})):
        row = {"fault": kind, "level": "I2C (Adafruit driver unchanged, in-process twin)"}
        try:
            # scaled clock running in the background: the Adafruit driver polls the status register (an event
            # clock would never advance during the poll)
            twin = build_twin(TwinConfig(name="e12_i2c", seed=5, clock="scaled", platform="drone",
                                         devices=["mlx90640"]))
            twin.start(services=False)
            try:
                time.sleep(0.8)
                dev = open_thermal("i2c-inproc", twin=twin)
                if kind != "none":
                    r = execute(twin, {"cmd": "fault", "kind": kind, "duration": 3.0, "params": params})
                    row["inject"] = str(r.get("expected", r.get("error")))
                ok = err = 0
                errs = set()
                t_start = time.perf_counter()
                ok_after_err = 0
                for _ in range(10):
                    try:
                        s = dev.read(1.5)
                        good = bool(np.isfinite(np.asarray(s.temps_c, float)).all())
                        ok += good
                        ok_after_err += good and err > 0
                    except Exception as e:  # noqa: BLE001 - counted, the loop continues
                        err += 1
                        errs.add(type(e).__name__)
                        time.sleep(0.5)            # application back-off before the next read
                row["reads_ok_after_first_error"] = ok_after_err
                row["wall_s"] = round(time.perf_counter() - t_start, 1)
                close_thermal(dev)
            finally:
                twin.stop()
            row.update(reads_ok=int(ok), read_errors=err, error_types=sorted(errs), crashed=False)
        except Exception as e:  # noqa: BLE001
            row.update(crashed=True, error=f"{type(e).__name__}: {e}"[:300])
        rows.append(row)
        print(row, flush=True)
    return rows


def main() -> int:
    t0 = time.perf_counter()
    cache = ROOT / "reports" / "e12" / "twin"
    rows = dataset_part(cache)
    base = next(r for r in rows if r["fault"] == "none")
    for r in rows:
        r["verdict"] = verdict(r, base)
    i2c = i2c_part()
    out = {"source": "TWIN", "sentence": TWIN_SENTENCE, "dataset_level": rows, "i2c_level": i2c,
           "wall_s": round(time.perf_counter() - t0, 1)}
    write_json(ROOT / "reports" / "e12" / "fault_rehearsal.json", out)
    L = ["# Fault rehearsal (12.13, Appendix T8) - TWIN", "", f"{TWIN_SENTENCE} Faults from satsim's catalogue "
         "(`docs/FAULTS_BY_EXPERIMENT.md`, row E12) injected into `e12_thermal_field_fire` (seed 121, 20 s, event "
         f"clock); command `python scripts/fault_rehearsal.py` ({out['wall_s']} s).", "",
         "| fault | expected (catalogue) | frames | DEGRADED frames | max bad px | hot-fire alarm recall | false alarms "
         "| glint alarms | max frame gap s | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("crashed"):
            L.append(f"| {r['fault']} | {r['expected']} | - | - | - | - | - | - | - | {r['verdict']}: {r['error']} |")
            continue
        L.append(f"| {r['fault']} | {r['expected']} | {r['frames']} | {r['degraded_frames']} | {r['max_bad_pixels']} | "
                 f"{r['hot_fire_alarm_recall']:.2f} | {r['false_alarms']} | {r['glint_alarms']} | "
                 f"{r['max_frame_gap_s']:.2f} | {r['verdict']} |")
    L += ["", "I2C level (unchanged Adafruit driver over the in-process twin's bus, scaled clock, 10 reads with "
          "1.5 s timeout and a 0.5 s back-off after an error; fault for 3 s):", "",
          "| fault | reads ok | read errors | reads ok after the first error (recovery) | error types | wall s | crashed |",
          "|---|---|---|---|---|---|---|"]
    for r in i2c:
        if "skipped" in r:
            L.append(f"| - | - | - | {r['skipped']} | - |")
        else:
            L.append(f"| {r['fault']} | {r.get('reads_ok', '-')} | {r.get('read_errors', '-')} | "
                     f"{r.get('reads_ok_after_first_error', '-')} | {', '.join(r.get('error_types', [])) or '-'} | "
                     f"{r.get('wall_s', '-')} | {r.get('crashed')} {r.get('error', '')} |")
    L += ["", "Not rehearsed here: `satsim faultproxy mlx90640_i2c --delay-ms 50` (a network-level delay on the "
          "shared twin's I2C bridge; it changes only read timing, which the I2C rows above already exercise with "
          "timeouts).", ""]
    (ROOT / "docs" / "FAULT_REHEARSAL.md").write_text("\n".join(L), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
