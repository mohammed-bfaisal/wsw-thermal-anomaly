#!/usr/bin/env python3
"""Record REAL MLX90640 frames on the Raspberry Pi into the NPZ container that
`thermalanomaly run --source npz:<file>` reads (src/thermalanomaly/io/container.py).

Standalone on purpose (numpy + the Adafruit driver only), so it runs on a Pi that has nothing else installed.

    python3 scripts/mlx_capture_pi.py --seconds 30 --hz 2 --alt 1.0 --out data/real_e12.npz --view
    thermalanomaly run --source npz:data/real_e12.npz --alt 1.0 --out reports/e12/real

Wiring (see the circuit diagram): VIN 3V3 (pin 1), GND (pin 9), SDA GPIO2 (pin 3), SCL GPIO3 (pin 5); address 0x33.
Setup on the Pi (once):
    sudo raspi-config nonint do_i2c 0
    echo 'dtparam=i2c_arm_baudrate=400000' | sudo tee -a /boot/firmware/config.txt && sudo reboot
    sudo apt install -y python3-venv i2c-tools && i2cdetect -y 1            # must show 33
    python3 -m venv --system-site-packages .venv-mlx && . .venv-mlx/bin/activate
    pip install adafruit-blinka rpi-lgpio adafruit-circuitpython-mlx90640
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

RATES = {0.5: "REFRESH_0_5_HZ", 1: "REFRESH_1_HZ", 2: "REFRESH_2_HZ", 4: "REFRESH_4_HZ", 8: "REFRESH_8_HZ"}
SHADES = " .:-=+*#%@"


def ascii_map(frame: np.ndarray) -> str:
    lo, hi = float(frame.min()), float(frame.max())
    span = max(hi - lo, 1e-6)
    rows = ["".join(SHADES[min(9, int((v - lo) / span * 9.999))] for v in row) for row in frame]
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=30.0, help="how long to record")
    ap.add_argument("--hz", type=float, default=2.0, choices=sorted(RATES), help="sensor refresh rate")
    ap.add_argument("--alt", type=float, default=0.0, help="sensor height above the scene in metres (for the log)")
    ap.add_argument("--out", default="data/real_e12.npz")
    ap.add_argument("--note", default="", help="what was in view, e.g. 'hot mug at 1 m'")
    ap.add_argument("--view", action="store_true", help="print an ASCII heat map of every frame")
    a = ap.parse_args()

    try:
        import adafruit_mlx90640
        import board
        import busio
    except ImportError as exc:
        print(f"missing driver ({exc}). On the Pi: pip install adafruit-blinka rpi-lgpio adafruit-circuitpython-mlx90640",
              file=sys.stderr)
        return 2
    try:
        i2c = busio.I2C(board.SCL, board.SDA)
        mlx = adafruit_mlx90640.MLX90640(i2c)
    except Exception as exc:  # noqa: BLE001
        print(f"MLX90640 not found on I2C ({exc}). Check wiring and that `i2cdetect -y 1` shows 33.", file=sys.stderr)
        return 3
    mlx.refresh_rate = getattr(adafruit_mlx90640.RefreshRate, RATES[a.hz])
    serial = "-".join(f"{x:04x}" for x in mlx.serial_number)
    print(f"MLX90640 found, serial {serial}, refresh {a.hz} Hz, recording {a.seconds:.0f} s -> {a.out}")

    buf = [0.0] * 768
    frames, stamps, bad = [], [], 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        try:
            mlx.getFrame(buf)
        except (ValueError, RuntimeError):  # occasional corrupt frame / stale subpage: skip it, count it
            bad += 1
            continue
        f = np.array(buf, np.float32).reshape(24, 32)
        frames.append(f)
        stamps.append(time.monotonic() - t0)
        print(f"t={stamps[-1]:6.1f}s  min {f.min():5.1f}  mean {f.mean():5.1f}  max {f.max():5.1f} C")
        if a.view:
            print(ascii_map(f))

    if not frames:
        print("no valid frames recorded", file=sys.stderr)
        return 4
    meta = {"source": "REAL", "sensor": "MLX90640", "serial": serial, "refresh_hz": a.hz, "alt_m": a.alt,
            "note": a.note, "bad_frames_skipped": bad, "captured_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "host": "raspberry-pi"}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=np.stack(frames), t=np.array(stamps, np.float64), meta=np.array(json.dumps(meta, sort_keys=True)))
    dur = stamps[-1] - stamps[0]
    print(f"saved {len(frames)} frames ({bad} corrupt skipped), achieved {len(frames) / max(dur, 1e-6):.2f} fps -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
