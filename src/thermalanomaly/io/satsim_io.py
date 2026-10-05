"""Optional satsim path: MLX90640 frames from the digital twin through the same interface the real part uses.

Three ways in, all through satsim's HAL so hardware day is a config change (``config/site.yaml``):

* ``i2c-inproc``: an in-process twin (``twin=`` object); the unchanged Adafruit ``adafruit_mlx90640`` driver reads
  EEPROM + RAM at 0x33 over satsim's ``SimBusIO`` (``satsim.hal.drivers.Mlx90640Thermal``).
* ``i2c-tcp``: the same unchanged Adafruit driver over the running twin's I2C bridge (endpoint ``mlx90640_i2c``).
  satsim's site loader has no TCP ``busio`` adapter for the thermal device (it falls back to the frame stream), so
  :class:`TcpBusIO` below wraps ``satsim.devices.i2c.I2CBridgeClient`` in the ``busio.I2C`` API.
  SHIM (labelled): see docs/SATSIM_REQUESTS.md E12-01.
* ``frames``: the twin's frame stream (endpoint ``thermal_frames``, ZeroMQ) through ``FrameStreamThermal``.

Ports come only from ``config/satsim_endpoints.json`` (written by ``satsim endpoints --write``); never hard-coded.
satsim is imported lazily: this module imports without satsim, and :func:`satsim_status` says why it cannot run.
Every frame returned is tagged TWIN (twin drivers) or REAL (``driver: real``) or REPLAY.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .container import FrameRecording

DEFAULT_ENDPOINTS = Path("config/satsim_endpoints.json")
TWIN_SENTENCE = "This result is from the digital twin; it has not been measured on hardware."


def satsim_status() -> tuple[bool, str]:
    """(importable, reason). Never raises."""
    try:
        import satsim  # noqa: F401
        from satsim.hal import drivers  # noqa: F401
    except Exception as e:  # noqa: BLE001 - optional dependency
        return False, f"satsim not installed ({type(e).__name__}: {e})"
    return True, "satsim importable"


def load_endpoints(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Endpoint registry from ``config/satsim_endpoints.json`` (name -> entry). Pure JSON, no satsim import."""
    p = Path(path) if path else DEFAULT_ENDPOINTS
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `satsim endpoints --write {p}`")
    return {e["name"]: e for e in json.loads(p.read_text())["endpoints"]}


def endpoint_port(name: str, path: str | Path | None = None) -> tuple[str, int]:
    e = load_endpoints(path)[name]
    return str(e.get("host") or "127.0.0.1"), int(e["port"])


class TcpBusIO:
    """``busio.I2C`` look-alike over satsim's TCP I2C bridge, for the unchanged Adafruit MLX90640 driver.

    SHIM (labelled, E12-01): satsim's ``open_device('thermal')`` has no TCP busio path for the twin.
    """

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        from satsim.devices.i2c import I2CBridgeClient

        self._c = I2CBridgeClient(host, port, timeout=timeout)
        self._locked = False

    def try_lock(self) -> bool:
        if self._locked:
            return False
        self._locked = True
        return True

    def unlock(self) -> None:
        self._locked = False

    def scan(self) -> list[int]:
        return [0x33]

    def writeto(self, address: int, buffer, *, start: int = 0, end: int | None = None) -> None:
        self._c.write_read(address, bytes(buffer[start:end]), 0)

    def readfrom_into(self, address: int, buffer, *, start: int = 0, end: int | None = None) -> None:
        end = len(buffer) if end is None else end
        data = self._c.write_read(address, b"", end - start)
        buffer[start:end] = data

    def writeto_then_readfrom(self, address: int, buffer_out, buffer_in, *, out_start: int = 0,
                              out_end: int | None = None, in_start: int = 0, in_end: int | None = None) -> None:
        in_end = len(buffer_in) if in_end is None else in_end
        data = self._c.write_read(address, bytes(buffer_out[out_start:out_end]), in_end - in_start)
        buffer_in[in_start:in_end] = data

    def read_control(self) -> bytes:
        """Control register 1 (0x800D), 2 bytes big-endian."""
        return self._c.write_read(0x33, bytes([0x80, 0x0D]), 2)

    def write_control(self, value: bytes) -> None:
        self._c.write_read(0x33, bytes([0x80, 0x0D]) + bytes(value), 0)

    def deinit(self) -> None:
        self._c.close()


def open_thermal(mode: str = "i2c-tcp", twin=None, endpoints_path: str | Path | None = None,
                 site_path: str | Path | None = None, refresh_hz: int = 2, clock=None):
    """Build and open a satsim HAL thermal device. ``mode``: i2c-inproc | i2c-tcp | frames | site."""
    from satsim.hal.drivers import FrameStreamThermal, Mlx90640Thermal

    if mode == "site":  # driver selected by config/site.yaml (twin | replay | real)
        from satsim_client import kit

        dev = kit.connect("thermal", site_config=str(site_path or "config/site.yaml"), twin=twin, clock=clock)
        return dev.open().start()
    if mode == "i2c-inproc":
        if twin is None:
            raise ValueError("i2c-inproc needs an in-process twin")
        from satsim.devices.i2c import SimBusIO

        return Mlx90640Thermal(SimBusIO(twin.i2c), driver="twin", refresh_hz=refresh_hz,
                               clock=clock or twin.clock).open().start()
    if mode == "i2c-tcp":
        host, port = endpoint_port("mlx90640_i2c", endpoints_path)
        bus = TcpBusIO(host, port)
        saved = bus.read_control()            # the shared twin's refresh setting; restored by close_thermal()
        dev = Mlx90640Thermal(bus, driver="twin", refresh_hz=refresh_hz, clock=clock).open().start()
        dev._e12_restore = (bus, saved)
        return dev
    if mode == "frames":
        host, port = endpoint_port("thermal_frames", endpoints_path)
        return FrameStreamThermal(endpoint=f"tcp://{host}:{port}", clock=clock).open().start()
    raise ValueError(f"unknown satsim thermal mode {mode!r}")


def close_thermal(dev) -> None:
    """Close a device from :func:`open_thermal`; restores the shared twin's control register if we changed it."""
    restore = getattr(dev, "_e12_restore", None)
    try:
        dev.close()
    except Exception:  # noqa: BLE001 - best effort
        pass
    if restore is not None:
        bus, saved = restore
        try:
            bus.write_control(saved)
        finally:
            bus.deinit()


def read_frames(dev, n: int, timeout_s: float = 10.0, advance=None) -> tuple[np.ndarray, np.ndarray, str]:
    """Read ``n`` frames from an opened HAL device: (frames (n,24,32), t (n,), source label).

    ``advance(dt)`` is called before each read for an in-process twin on an event clock (moves simulated time).
    """
    frames, ts, src = [], [], "TWIN"
    for _ in range(n):
        if advance is not None:
            advance()
        s = dev.read(timeout_s)
        temps = np.asarray(s.temps_c, float).reshape(24, 32)
        frames.append(temps)
        ts.append(float(getattr(s.prov, "t_sensor", len(ts))))
        src = {"twin": "TWIN", "replay": "REPLAY", "real": "REAL"}.get(str(s.prov.source).lower(), "TWIN")
    return np.array(frames), np.array(ts), src


def record_twin(n: int = 10, mode: str = "i2c-tcp", twin=None, scenario: str | None = None, seed: int | None = None,
                profile: str = "nominal", endpoints_path: str | Path | None = None, advance=None,
                refresh_hz: int = 2) -> FrameRecording:
    """Frames from the twin as a FrameRecording tagged with satsim provenance (Appendix T3)."""
    dev = open_thermal(mode, twin=twin, endpoints_path=endpoints_path, refresh_hz=refresh_hz)
    try:
        frames, t, src = read_frames(dev, n, advance=advance)
    finally:
        close_thermal(dev)
    meta: dict[str, Any] = {"source": src, "mode": mode, "scenario": scenario, "seed": seed, "profile": profile,
                            "device": "MLX90640 @0x33 via satsim HAL"}
    try:
        from satsim_client import kit

        meta.update(kit.provenance(src.lower(), scenario=scenario, seed=seed, profile=profile))
    except Exception:  # noqa: BLE001 - provenance never fails the read
        meta["sentence"] = TWIN_SENTENCE if src == "TWIN" else ""
    meta["source"] = src
    return FrameRecording(frames=frames, t=t, meta=meta)
