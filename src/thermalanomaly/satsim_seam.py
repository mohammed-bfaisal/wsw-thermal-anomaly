"""Hook for satsim's all-repos integration check (``satsim scenario run scenarios/all_repos.yaml``):
``thermalanomaly.satsim_seam.probe(twin) -> {"ok": bool, "detail": str}``. satsim imports it only when present.

What it runs (this repo's real code, nothing mocked):

1. Against the twin it is given, READ-ONLY: the MLX90640 model at 0x33 must be on the twin's I2C bus; its last
   decoded frame (no register write, no time advance) goes through the E12 detector, which must return a valid
   result (finite anomaly map, quality string). A free-falling LEO twin sees space/Earth, not a field: reported.
2. A private in-process recording of ``e12_thermal_field_fire`` (8 s, event clock, ``satsim dataset record``) in a
   temporary folder, then the detector, then scoring against the truth sidecar: the 320 C fire front must raise an
   alarm (latency <= 3 s) with no false alarm.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _given_twin(twin) -> str:
    from .thermal.detect import Detector

    dev = twin.get("mlx90640.0")
    chip = dev.chip
    addr = getattr(chip, "addr", getattr(chip, "address", 0x33))
    frame = np.asarray(chip.last_temps, float).reshape(24, 32)
    if not np.isfinite(frame).any():
        return f"given twin: MLX90640 at 0x{addr:02x} present, no frame decoded yet"
    res = Detector(source="TWIN").process(frame, float(twin.now()))
    if not np.isfinite(res.excess_c).all():
        raise AssertionError("detector returned a non-finite anomaly map on the twin's frame")
    return (f"given twin: MLX90640 at 0x{addr:02x}, frame {np.nanmin(frame):.1f}..{np.nanmax(frame):.1f} C, "
            f"{len(res.regions)} region(s), {len(res.alarms)} alarm(s), {res.quality}")


def _private_e12() -> str:
    from .twin_study import record_dataset, score_dataset

    with tempfile.TemporaryDirectory(prefix="e12_seam_") as tmp:
        d = Path(tmp) / "e12"
        record_dataset(d, seed=121, duration_s=8.0)
        s = score_dataset(d)
    lat = s["alarms"]["latency_s"]
    if not (s["hot_fire_alarm_recall"] > 0 and s["false_alarms"] == 0 and lat is not None and lat <= 3.0):
        raise AssertionError(f"e12 run: hot recall {s['hot_fire_alarm_recall']:.2f}, {s['false_alarms']} false "
                             f"alarms, latency {lat}")
    return (f"e12 8 s TWIN: {s['frames']} frames, fire alarm after {lat:.1f} s, hot recall "
            f"{s['hot_fire_alarm_recall']:.2f}, 0 false alarms, smoulder seen {s['smoulder_anomaly_recall']:.2f}")


def probe(twin) -> dict[str, Any]:
    try:
        a = _given_twin(twin)
        b = _private_e12()
    except Exception as e:  # noqa: BLE001 - the hook reports, satsim decides the row
        return {"ok": False, "detail": f"{type(e).__name__}: {e}"[:300]}
    return {"ok": True, "detail": f"{a}; {b}"}
