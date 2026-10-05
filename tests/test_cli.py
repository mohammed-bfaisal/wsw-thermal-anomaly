"""12.10 CLI and pipeline: sources, outputs, demo pacing under an event clock, profile labels."""

import json
from pathlib import Path

import numpy as np

from thermalanomaly.cli import main
from thermalanomaly.clock import EventClock
from thermalanomaly.io.container import FrameRecording, save_recording
from thermalanomaly.pipeline import ascii_map, load_source, profile, run

ROOT = Path(__file__).resolve().parents[1]


def test_run_synthetic_writes_outputs(tmp_path, capsys):
    assert main(["run", "--source", "synthetic", "--frames", "8", "--out", str(tmp_path / "o")]) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["source"] == "SIMULATED" and "SIMULATED" in s["honesty"]
    assert s["frames"] == 8 and s["first_alarm_frame"] is not None and s["first_alarm_frame"] >= 3   # onset frame 3
    assert s["ms_per_frame"]["pi5"] == "NOT MEASURED"
    assert (tmp_path / "o" / "anomaly_map.png").stat().st_size > 1000
    assert "[SIMULATED]" in capsys.readouterr().out


def test_run_golden_twin_dataset(tmp_path):
    assert main(["run", "--source", f"dataset:{ROOT / 'data' / 'golden_e12'}", "--no-plot",
                 "--out", str(tmp_path)]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["source"] == "TWIN" and s["honesty"].startswith("This result is from the digital twin")
    assert s["first_alarm_frame"] is not None


def test_run_unchanged_on_a_real_recording(tmp_path):
    rec = load_source("synthetic", n_frames=6, seed=2)
    real = FrameRecording(frames=rec.frames, t=rec.t, meta={"source": "REAL", "alt_m": 40.0})
    p = save_recording(tmp_path / "real.npz", real)
    assert main(["run", "--source", f"npz:{p}", "--no-plot", "--out", str(tmp_path / "o")]) == 0
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["source"] == "REAL" and s["honesty"] == "REAL sensor frames."


def test_bad_source_exits_2(tmp_path, capsys):
    assert main(["run", "--source", "npz:does_not_exist.npz", "--out", str(tmp_path)]) == 2
    assert "cannot open source" in capsys.readouterr().err


def test_demo_paces_with_injected_clock():
    rec = load_source("synthetic", n_frames=5, seed=1)
    clk = EventClock()
    lines = []
    s = run(rec, None, demo=True, clock=clk, refresh_hz=4.0, printer=lines.append)
    assert clk.now() == 4 * 0.5                      # 5 frames at 0.5 s (4 Hz subpages = 2 full frames / s)
    assert sum(1 for x in lines if x.startswith("[SIMULATED] frame")) == 5
    assert s["frame_period_s"] == 0.5


def test_ascii_map_symbols():
    cm = np.zeros((2, 3), np.int8)
    cm[0, 0], cm[0, 1] = 2, 1
    ex = np.zeros((2, 3))
    ex[1, 2] = 1.5
    assert ascii_map(cm, ex) == "#w.\n..+"


def test_profile_labels_pi_not_measured():
    p = profile(20)
    assert p["pi5_ms"] == "NOT MEASURED" and p["ms_median"] > 0 and p["host"] == "this PC"
