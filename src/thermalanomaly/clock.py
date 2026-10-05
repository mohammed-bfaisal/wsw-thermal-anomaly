"""Injected clock (PLAN_00 Appendix T2). Same method names as ``satsim_client.clock``: now(), wall(), sleep()."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float: ...

    def wall(self) -> float: ...

    def sleep(self, dt: float) -> None: ...


class WallClock:
    """Real time; used on hardware day and in the live demo."""

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()

    def sleep(self, dt: float) -> None:
        if dt > 0:
            time.sleep(dt)


class EventClock:
    """Deterministic simulated time: sleep() advances time instantly (tests, studies)."""

    def __init__(self, t0: float = 0.0, epoch: float = 1_791_000_000.0):
        self.t = float(t0)
        self.epoch = epoch

    def now(self) -> float:
        return self.t

    def wall(self) -> float:
        return self.epoch + self.t

    def sleep(self, dt: float) -> None:
        self.t += max(0.0, float(dt))
