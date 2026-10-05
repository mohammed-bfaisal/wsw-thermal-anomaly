"""12.10 end-to-end run: frames from a source -> detector -> anomaly maps, regions, latency, report files.

Sources (``--source``):
  synthetic            the repo's frame simulator (SIMULATED), a scene with one fire (``--seed``, ``--alt``)
  npz:<path>           a recording made with ``save_recording`` (source tag taken from the file)
  dataset:<dir>        a ``satsim dataset record`` directory (thermal.npz + dataset.json), no satsim import (REPLAY
                       of a TWIN recording keeps its TWIN tag; a real recording says REAL)
  satsim[:<mode>]      live frames from satsim's HAL (mode i2c-tcp | frames | site | i2c-inproc; default i2c-tcp)

The pipeline runs unchanged on a real recording: give it ``npz:`` or ``dataset:`` with ``source: REAL``.
Pacing uses an injected clock (Appendix T2): ``EventClock`` for tests and replays, ``WallClock`` for the live demo.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .clock import EventClock
from .io.container import FrameRecording, load_recording
from .thermal.detect import Detector, DetectorConfig, load_config

TWIN_SENTENCE = "This result is from the digital twin; it has not been measured on hardware."
HONESTY = {
    "SIMULATED": "SIMULATED - synthetic frames from this repo's simulator; not a field measurement.",
    "TWIN": TWIN_SENTENCE,
    "REPLAY": "REPLAY of a recorded dataset; see its provenance for the original source.",
    "REAL": "REAL sensor frames.",
}


def load_source(spec: str, n_frames: int = 20, seed: int = 1, alt_m: float = 40.0) -> FrameRecording:
    if spec == "synthetic":
        from .sim.scenes import SceneConfig, random_fire, simulate_sequence
        from .thermal.geometry import SensorModel

        rng = np.random.default_rng(seed)
        sensor = SensorModel()
        fire = random_fire(rng, alt_m, 2.0, 500.0, sensor=sensor, onset_s=3 * sensor.frame_period_s - 1e-6)
        rec, _, _ = simulate_sequence(SceneConfig(alt_m=alt_m, seed=seed, fires=[fire], sensor=sensor), n_frames)
        return rec
    if spec.startswith("npz:"):
        return load_recording(spec[4:], with_truth=False)
    if spec.startswith("dataset:"):
        from .io.satsim_dataset import read_dataset

        return read_dataset(spec[8:])
    if spec == "satsim" or spec.startswith("satsim:"):
        from .io.satsim_io import record_twin, satsim_status

        ok, why = satsim_status()
        if not ok:
            raise RuntimeError(why)
        mode = spec.split(":", 1)[1] if ":" in spec else "i2c-tcp"
        return record_twin(n_frames, mode=mode)
    raise ValueError(f"unknown source {spec!r} (synthetic | npz:<path> | dataset:<dir> | satsim[:mode])")


def ascii_map(class_map: np.ndarray, excess: np.ndarray) -> str:
    """One character per pixel: '.' normal, '+' excess >= 1 C, 'w' warm/dry region, '#' burning/hotspot."""
    rows = []
    for r in range(class_map.shape[0]):
        line = []
        for c in range(class_map.shape[1]):
            k = int(class_map[r, c])
            line.append("#" if k == 2 else "w" if k == 1 else "+" if excess[r, c] >= 1.0 else ".")
        rows.append("".join(line))
    return "\n".join(rows)


def run(rec: FrameRecording, out: str | Path | None = None, config: DetectorConfig | dict | str | None = None,
        demo: bool = False, clock=None, refresh_hz: float | None = None, printer=print, plot: bool = True,
        alt_m: float | None = None) -> dict[str, Any]:
    """Process every frame; returns the summary dict (also written to ``out``/summary.json)."""
    if isinstance(config, str | Path):
        cfg = load_config(config)
    elif isinstance(config, DetectorConfig):
        cfg = config
    else:
        cfg = DetectorConfig.from_dict(config or {})
    alt = alt_m if alt_m is not None else rec.meta.get("alt_m")
    if alt is not None and math.isfinite(float(alt)):
        cfg = DetectorConfig.from_dict({**cfg.to_dict(), "alt_m": float(alt)})
    src = rec.source
    det = Detector(cfg, source=src)
    clock = clock or EventClock()
    period = 1.0 / refresh_hz * 2.0 if refresh_hz else (float(np.median(np.diff(rec.t))) if len(rec) > 1 else 1.0)
    frames_out, ms = [], []
    first_alarm = None
    best = None
    t_start = clock.now()
    for i, (f, t) in enumerate(zip(rec.frames, rec.t)):
        t_due = t_start + i * period
        if demo:
            clock.sleep(t_due - clock.now())                 # pace to the sensor's frame rate
        res = det.process(f, float(t))
        ms.append(res.latency_ms)
        frames_out.append(res.summary())
        if res.alarms and first_alarm is None:
            first_alarm = i
        score = max((g.score for g in res.regions), default=0.0)
        if best is None or score > best[0]:
            best = (score, i, res)
        if demo:
            printer(f"[{src}] frame {i} t={t:.2f}s  {len(res.regions)} region(s), {len(res.alarms)} alarm(s), "
                    f"{res.latency_ms:.1f} ms  {res.quality}")
            printer(ascii_map(res.class_map, res.excess_c))
            for g in res.regions:
                printer(f"   {g.cls:16s} {g.reason}")
    lat = None if first_alarm is None else float(rec.t[first_alarm] - rec.t[0])
    summary = {
        "source": src, "honesty": HONESTY.get(src, ""), "frames": len(rec), "frame_period_s": period,
        "alt_m": cfg.alt_m,
        "meta": {k: v for k, v in rec.meta.items() if isinstance(v, str | int | float | type(None))},
        "first_alarm_frame": first_alarm, "first_alarm_after_s": lat,
        "ms_per_frame": {"median": float(np.median(ms)) if ms else None, "p95": float(np.percentile(ms, 95)) if ms
                         else None, "max": float(np.max(ms)) if ms else None, "host": "this PC",
                         "pi5": "NOT MEASURED"},
        "results": frames_out,
    }
    if out is not None:
        o = Path(out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
        if plot and best is not None:
            plot_anomaly(best[2], o / "anomaly_map.png", f"{src}: frame {best[1]} (highest score)")
            summary["anomaly_map"] = str(o / "anomaly_map.png")
    return summary


def plot_anomaly(res, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    im = ax[0].imshow(res.excess_c, cmap="inferno", vmin=0, vmax=max(5.0, float(np.nanmax(res.excess_c))))
    fig.colorbar(im, ax=ax[0], label="excess over local background (C)")
    ax[1].imshow(res.class_map, cmap="viridis", vmin=0, vmax=2)
    for g in res.regions:
        ax[1].annotate(g.cls.split("_")[0], (g.centroid_rc[1], g.centroid_rc[0]), color="w", fontsize=7)
    ax[0].set_title("anomaly map", fontsize=9)
    ax[1].set_title("classes: normal / warm_dry / burning", fontsize=9)
    fig.suptitle(f"{title} [{res.source}]", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def profile(n_frames: int = 200, seed: int = 3) -> dict[str, Any]:
    """Milliseconds per frame of the detector on this machine (Pi 5 column NOT MEASURED)."""
    rec = load_source("synthetic", n_frames=min(n_frames, 60), seed=seed)
    frames = [rec.frames[i % len(rec)] for i in range(n_frames)]
    det = Detector(DetectorConfig(), source="SIMULATED")
    ms = []
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        det.process(f, float(i))
        ms.append((time.perf_counter() - t0) * 1e3)
    budget = {hz: 2000.0 / hz for hz in (2, 4, 8, 16, 32, 64)}   # ms per full frame (two subpages)
    med = float(np.median(ms))
    return {"frames": n_frames, "ms_median": med, "ms_p95": float(np.percentile(ms, 95)),
            "ms_max": float(np.max(ms)), "host": "this PC", "pi5_ms": "NOT MEASURED",
            "budget_ms_per_frame": budget, "realtime_on_this_pc_up_to_hz": max(h for h, b in budget.items()
                                                                                if b >= med) if med <= 1000 else None}

