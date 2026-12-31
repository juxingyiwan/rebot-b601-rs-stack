"""Shared hardware boundary contracts between RebotB601Adapter and backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import threading
from typing import Any, Literal, Protocol

import numpy as np


@dataclass(frozen=True)
class HardwareSnapshot:
    """Measured 7-axis physical motor state and telemetry."""

    physical_deg: tuple[float, ...]
    motor_temperature_c: dict[str, float]
    can_motor_temperature_c: dict[str, float]
    temperature_max_c: float
    temperature_compat_c: dict[str, float] = field(default_factory=dict)
    modes: dict[str, int] = field(default_factory=dict)
    motor_torque_nm: dict[str, float] = field(default_factory=dict)
    captured_wall_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MotionReceipt:
    """Outcome of one bounded joint trajectory or stationary hold."""

    ok: bool
    measured_deg: tuple[float, ...]
    ticks: int
    duration_s: float
    execution_outcome: Literal["none", "partial", "unknown"] | None = None
    stop_confirmed: bool = True
    requires_operator_recovery: bool = False
    reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShutdownReport:
    """Verified outcome of main-thread homing, disable, and resource release."""

    reason: str
    homing: Literal["not_required", "completed", "skipped_emergency", "failed"]
    gripper_released: bool
    disable: Literal["not_required", "commands_sent", "verified_mode0", "held_off_zero", "failed"]
    verified_modes: dict[str, int | None] = field(default_factory=dict)
    errors: tuple[str, ...] = ()
    elapsed_s: float = 0.0


class B601HardwareProtocol(Protocol):
    """Unified interface satisfied by both RealB601Hardware and FakeB601Hardware."""

    is_fake: bool
    shutdown_requested: threading.Event
    shutdown_complete: threading.Event
    shutdown_report: ShutdownReport | None
    fault_reason: str | None
    fault_diagnostics: dict[str, Any]

    def open_observation(self) -> None: ...

    def enable(self) -> None: ...

    def read_state(self) -> HardwareSnapshot: ...

    def observe(self, cameras: Sequence[str] | None = None) -> tuple[HardwareSnapshot, dict[str, np.ndarray]]: ...

    def execute_joint_trajectory(self, waypoints_physical_deg: Sequence[Sequence[float]]) -> MotionReceipt: ...

    def hold(self, duration_s: float, *, gripper_deg: float | None = None) -> MotionReceipt: ...

    def stop(self, reason: str = "rap_stop") -> dict[str, Any]: ...

    def run_safe_home(
        self,
        *,
        release_gripper: bool = True,
        close_gripper: bool = False,
        preserve_gripper: bool = False,
        phase: str = "return_home",
    ) -> MotionReceipt: ...

    def safe_shutdown(self, reason: str, *, emergency: bool = False) -> ShutdownReport: ...

    def close(self) -> None: ...
