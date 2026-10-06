"""12.13 satsim connection (Appendix T1, T3, T7). Tests that need satsim skip with the reason 'satsim not installed';
tests that need the shared twin skip with 'twin not running'. The replay tests need neither."""

import json
import socket
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from thermalanomaly.io.container import FrameRecording, save_recording
from thermalanomaly.io.satsim_dataset import read_dataset
from thermalanomaly.io.satsim_io import endpoint_port, satsim_status
from thermalanomaly.pipeline import load_source, run

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data" / "golden_e12"
SATSIM, WHY = satsim_status()
needs_satsim = pytest.mark.skipif(not SATSIM, reason="satsim not installed")


def _twin_up() -> bool:
    try:
        host, port = endpoint_port("mlx90640_i2c", ROOT / "config" / "satsim_endpoints.json")
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def test_site_ports_come_from_the_endpoint_registry():
    site = yaml.safe_load((ROOT / "config" / "site.yaml").read_text())
    th = site["devices"]["thermal"]
    assert th["driver"] in ("twin", "replay", "real")
    host, port = endpoint_port("mlx90640_i2c", ROOT / "config" / "satsim_endpoints.json")
    assert (th["twin"]["host"], th["twin"]["port"]) == (host, port)


def test_no_hard_coded_satsim_ports_in_src():
    for p in (ROOT / "src").rglob("*.py"):
        txt = p.read_text(encoding="utf-8")
        for port in ("7712", "7714", "7710"):
            assert port not in txt, f"{p.name} hard-codes port {port}"


def test_golden_replay_dataset_offline():
    size = sum(p.stat().st_size for p in GOLDEN.iterdir())
    assert size < 1_000_000
    rec = read_dataset(GOLDEN)
    assert rec.source == "TWIN" and rec.meta["scenario"] == "e12_thermal_field_fire" and rec.meta["satsim_commit"]
    s = run(rec, None)
    assert s["first_alarm_frame"] is not None and s["first_alarm_frame"] <= 3
    assert s["honesty"].startswith("This result is from the digital twin")


@pytest.mark.parametrize("src", ["SIMULATED", "TWIN", "REPLAY", "REAL"])
def test_report_records_which_source_produced_the_dataset(tmp_path, src):
    rec = load_source("synthetic", n_frames=4, seed=1)
    p = save_recording(tmp_path / "r.npz", FrameRecording(rec.frames, rec.t, {"source": src, "alt_m": 40.0}))
    s = run(load_source(f"npz:{p}"), tmp_path / "out", plot=False)
    doc = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert doc["source"] == src and all(r["source"] == src for r in doc["results"]) and s["honesty"]


@needs_satsim
def test_inprocess_twin_through_unchanged_adafruit_driver():
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig

    from thermalanomaly.io.satsim_io import close_thermal, open_thermal, read_frames

    # The Adafruit driver polls the status register until a subpage is ready, so the in-process twin must run on
    # its own (scaled) clock in the background, as `satsim conformance --inproc` does; an event clock would never
    # advance during the driver's poll (ATTEMPT_LOG 12.13).
    twin = build_twin(TwinConfig(clock="scaled", seed=7, platform="drone", devices=["mlx90640"]))
    twin.start(services=False)
    try:
        time.sleep(0.8)
        dev = open_thermal("i2c-inproc", twin=twin)
        try:
            frames, t, src = read_frames(dev, 3, timeout_s=5.0)
        finally:
            close_thermal(dev)
    finally:
        twin.stop()
    assert frames.shape == (3, 24, 32) and np.isfinite(frames).all() and src == "TWIN"
    assert -40 < frames.min() and frames.max() < 1000           # the drone scene has a fire: > 300 C core possible


@needs_satsim
def test_seam_probe_on_inprocess_twin():
    from satsim.assembly import build_twin
    from satsim.core.config import TwinConfig

    from thermalanomaly.satsim_seam import probe

    twin = build_twin(TwinConfig.model_validate({"clock": "event", "seed": 3}))
    twin.step(0.0)
    twin.run_for(1.0)
    r = probe(twin)
    assert r["ok"], r["detail"]
    assert "fire alarm after" in r["detail"]


@needs_satsim
@pytest.mark.skipif(not _twin_up(), reason="twin not running")
def test_shared_twin_over_tcp_restores_its_control_register():
    from satsim.hal.bridge_busio import BridgeBusIO

    from thermalanomaly.io.satsim_io import _control, record_twin

    host, port = endpoint_port("mlx90640_i2c", ROOT / "config" / "satsim_endpoints.json")
    bus = BridgeBusIO(host, port)
    before = _control(bus)
    bus.deinit()
    rec = record_twin(2, mode="i2c-tcp", endpoints_path=ROOT / "config" / "satsim_endpoints.json")
    bus = BridgeBusIO(host, port)
    after = _control(bus)
    bus.deinit()
    assert rec.source == "TWIN" and rec.frames.shape == (2, 24, 32) and before == after


def test_score_golden_dataset_offline_against_truth():
    from thermalanomaly.twin_study import score_dataset

    s = score_dataset(GOLDEN)
    assert s["source"] == "TWIN" and s["false_alarms"] == 0
    assert s["hot_fire_alarm_recall"] >= 0.85 and s["smoulder_anomaly_recall"] >= 0.9
    assert s["alarms"]["latency_s"] <= 2.0 and s["sentence"].startswith("This result is from the digital twin")


def test_worst_case_choice_prefers_best_minimum_then_current():
    from thermalanomaly.twin_study import worst_case_choice

    rows = [{"candidate": "a", "f1": 0.9}, {"candidate": "a", "f1": 0.5},
            {"candidate": "b", "f1": 0.7}, {"candidate": "b", "f1": 0.7},
            {"candidate": "c", "f1": 0.7}, {"candidate": "c", "f1": 0.7}]
    assert worst_case_choice(rows)["candidate"] in ("b", "c")
    assert worst_case_choice(rows, prefer="c")["candidate"] == "c"      # exact tie -> current configuration


@needs_satsim
@pytest.mark.skipif(not _twin_up(), reason="twin not running")
def test_site_file_tcp_bus_builds_vendor_driver_e12_01():
    """E12-01 (satsim a208136): config/site.yaml `driver: twin, bus: tcp` -> Mlx90640Thermal over the 7712 bridge."""
    from satsim.hal.bridge_busio import BridgeBusIO

    from thermalanomaly.io.satsim_io import _control, _set_control, close_thermal, open_thermal, read_frames

    host, port = endpoint_port("mlx90640_i2c", ROOT / "config" / "satsim_endpoints.json")
    bus = BridgeBusIO(host, port)
    saved = _control(bus)                    # shared twin: put its refresh setting back afterwards
    try:
        dev = open_thermal("site", site_path=ROOT / "config" / "site.yaml")
        try:
            assert type(dev).__name__ == "Mlx90640Thermal"
            frames, _, src = read_frames(dev, 1)
        finally:
            close_thermal(dev)
    finally:
        _set_control(bus, saved)
        bus.deinit()
    assert src == "TWIN" and frames.shape == (1, 24, 32)
