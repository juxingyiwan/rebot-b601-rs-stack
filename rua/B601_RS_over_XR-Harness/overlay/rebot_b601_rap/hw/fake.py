"""Deterministic offline B601-RS hardware simulator implementing the full safety FSM.

Supports thermal injection, fault injection, startup auto-home, release-before-home,
emergency disable skipping home, and mode=0 verification with zero CAN/camera I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
import threading
import time

import numpy as np

from .config import JOINTS, StationConfig
from .kinematics import B601Kinematics, opening_to_gripper_deg
from .safety import (
    CoordinatedTarget,
    SafetyError,
    ThermalGuard,
    TrackingError,
    TrackingGovernor,
)
from .protocol import HardwareSnapshot, MotionReceipt, ShutdownReport


class FakeB601Hardware:
    """In-memory B601-RS backend mirroring RealB601Hardware lifecycle and receipts."""

    is_fake = True

    def __init__(
        self,
        cfg: StationConfig,
        *,
        initial_deg: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        initial_temp_c: float = 30.0,
    ) -> None:
        self.cfg = cfg
        self.kinematics = B601Kinematics(tcp=cfg.tcp, limits_deg=cfg.limits_deg)
        self.thermal = ThermalGuard(cfg.thermal)
        self.limits = np.asarray(cfg.limits_deg, dtype=np.float64)
        self.speeds = np.array([cfg.motion.arm_speed_deg_s] * 6 + [cfg.motion.gripper_speed_deg_s], dtype=np.float64)

        self._lock = threading.RLock()
        self.position = np.asarray(initial_deg, dtype=np.float64).copy()
        self.command = self.position.copy()
        self.temps = {joint: float(initial_temp_c) for joint in JOINTS}
        self.can_temps = {joint: float(initial_temp_c) for joint in JOINTS}
        self.modes = {joint: 0 for joint in JOINTS}
        self.torques: dict[str, float] = {joint: 0.0 for joint in JOINTS}
        self.gripper_min_deg: float | None = None
        self.enabled = False
        self.opened = False
        self.emergency_requested = False
        self.startup_homed = False
        self.shutdown_events: list[str] = []
        self.fault_reason: str | None = None
        self.fault_diagnostics: dict[str, Any] = {}
        self.homing_fail_reason: str | None = None
        self.shutdown_requested = threading.Event()
        self.shutdown_complete = threading.Event()
        self.shutdown_report: ShutdownReport | None = None
        self.enabled_at_monotonic: float | None = None
        self.last_feedback_lag_deg: np.ndarray = np.zeros(6, dtype=np.float64)

    # Test hooks
    def inject_temperature(self, joint: str, temp_c: float, *, source: str = "both") -> None:
        with self._lock:
            if source in ("sdk", "both"):
                self.temps[joint] = float(temp_c)
            if source in ("can", "both"):
                self.can_temps[joint] = float(temp_c)

    def inject_fault(self, reason: str) -> None:
        with self._lock:
            self.fault_reason = reason
            self.emergency_requested = True
            self.shutdown_requested.set()

    def inject_tracking_lag(self, lag_deg: Sequence[float]) -> None:
        with self._lock:
            self.last_feedback_lag_deg = np.asarray(lag_deg, dtype=np.float64)

    def inject_torque(self, joint: str, torque_nm: float) -> None:
        with self._lock:
            self.torques[joint] = float(torque_nm)

    def inject_gripper_contact(self, min_deg: float | None, *, torque_nm: float = 0.0) -> None:
        with self._lock:
            self.gripper_min_deg = None if min_deg is None else float(min_deg)
            self.torques["gripper"] = float(torque_nm)

    def inject_homing_failure(self, reason: str | None) -> None:
        with self._lock:
            self.homing_fail_reason = reason

    def _is_at_zero(self) -> bool:
        arm_ok = bool(np.all(np.abs(self.position[:6]) <= self.cfg.shutdown.startup_arm_zero_tol_deg))
        grip_ok = bool(abs(self.position[6]) <= self.cfg.shutdown.startup_gripper_zero_tol_deg)
        return arm_ok and grip_ok

    def _make_frame(self, name: str) -> np.ndarray:
        spec = self.cfg.cameras.specs()[name]
        frame = np.zeros((spec.height, spec.width, 3), dtype=np.uint8)
        base_color = {"front": (30, 80, 140), "side": (60, 120, 70)}.get(name, (90, 90, 130))
        frame[:, :] = base_color
        # Draw a deterministic marker shifting with wrist_roll and gripper so tests see change.
        cx = int(np.clip(spec.width * (0.5 + self.position[5] / 360.0), 10, spec.width - 10))
        cy = int(np.clip(spec.height * (0.5 - self.position[6] / 700.0), 10, spec.height - 10))
        frame[cy - 6 : cy + 6, cx - 6 : cx + 6] = (240, 220, 80)
        return frame

    def open_observation(self) -> None:
        with self._lock:
            self.thermal.evaluate(self.temps, self.can_temps)
            self.opened = True

    def enable(self) -> None:
        with self._lock:
            if not self.opened:
                self.open_observation()
            if self.fault_reason is not None:
                raise SafetyError(f"Hardware fault latched: {self.fault_reason}")
            if not self.thermal.startup_allowed(self.temps, self.can_temps):
                raise SafetyError(f"Startup temperature must be below {self.cfg.thermal.startup_max_c} C")
            self.modes = {joint: 2 for joint in JOINTS}
            self.enabled = True
            self.enabled_at_monotonic = time.monotonic()
            self.command = self.position.copy()
            if not self._is_at_zero():
                self.shutdown_events.append("startup_front_retreat")
                self.kinematics.plan_front_retreat(
                    self.position,
                    forward_limit_m=self.cfg.shutdown.front_home_limit_m,
                    clearance_m=self.cfg.shutdown.front_home_clearance_m,
                )
                self.position[:] = 0.0
                self.command[:] = 0.0
                self.startup_homed = True
                self.shutdown_events.append("startup_home_completed")
            else:
                self.shutdown_events.append("startup_already_at_zero")

    def read_state(self) -> HardwareSnapshot:
        with self._lock:
            status = self.thermal.evaluate(self.temps, self.can_temps)
            return HardwareSnapshot(
                physical_deg=tuple(float(v) for v in self.position),
                motor_temperature_c=dict(self.temps),
                can_motor_temperature_c=dict(self.can_temps),
                temperature_max_c=status.peak_c,
                temperature_compat_c=dict(status.compat_readings),
                modes=dict(self.modes),
                motor_torque_nm=dict(self.torques),
                captured_wall_s=time.time(),
            )

    def observe(
        self,
        cameras: Sequence[str] | None = None,
    ) -> tuple[HardwareSnapshot, dict[str, np.ndarray]]:
        configured = tuple(self.cfg.cameras.specs())
        names = configured if cameras is None else tuple(cameras)
        for name in names:
            if name not in configured:
                raise ValueError(f"Unknown camera: {name}")
        snap = self.read_state()
        return snap, {name: self._make_frame(name) for name in names}

    def execute_joint_trajectory(
        self,
        waypoints_physical_deg: Sequence[Sequence[float]],
    ) -> MotionReceipt:
        with self._lock:
            if not self.enabled or self.shutdown_complete.is_set():
                return MotionReceipt(
                    False, tuple(float(v) for v in self.position), 0, 0.0,
                    execution_outcome="none", stop_confirmed=True,
                    requires_operator_recovery=True, reason="hardware_not_enabled",
                )
            if self.fault_reason is not None:
                return MotionReceipt(
                    False, tuple(float(v) for v in self.position), 0, 0.0,
                    execution_outcome="none", stop_confirmed=True,
                    requires_operator_recovery=True, reason=self.fault_reason,
                )
            waypoints = [np.asarray(wp, dtype=np.float64) for wp in waypoints_physical_deg]
            for idx, wp in enumerate(waypoints):
                if wp.shape != (7,) or not np.isfinite(wp).all():
                    raise ValueError(f"Invalid waypoint at index {idx}")
                if np.any(wp < self.limits[:, 0]) or np.any(wp > self.limits[:, 1]):
                    return MotionReceipt(
                        False, tuple(float(v) for v in self.position), 0, 0.0,
                        execution_outcome="none", stop_confirmed=True,
                        reason="joint_limits_exceeded",
                        diagnostics={"waypoint_index": idx},
                    )

            period = 1.0 / self.cfg.motion.hz
            governor = TrackingGovernor(self.cfg.tracking, arm_speed_deg_s=self.cfg.motion.arm_speed_deg_s)
            total_ticks = 0
            total_duration = 0.0
            for wp_idx, wp in enumerate(waypoints):
                motion = CoordinatedTarget(self.command, wp, self.speeds)
                governor.start_sample()
                while True:
                    t_status = self.thermal.evaluate_debounced(self.temps, self.can_temps)
                    if t_status.action != "ok":
                        self.fault_reason = f"thermal_{t_status.action}"
                        self.fault_diagnostics = {
                            "peak_c": t_status.peak_c, "peak_joint": t_status.peak_joint,
                            "consecutive_over_limit": t_status.consecutive_over_limit,
                            "motor_temperature_c": dict(self.temps),
                            "glitch_readings": dict(t_status.glitch_readings),
                            "waypoint_index": wp_idx,
                        }
                        self.shutdown_requested.set()
                        return MotionReceipt(
                            False, tuple(float(v) for v in self.position), total_ticks, total_duration,
                            execution_outcome="partial" if total_ticks > 0 else "none",
                            stop_confirmed=True,
                            requires_operator_recovery=True,
                            reason=self.fault_reason,
                            diagnostics=dict(self.fault_diagnostics),
                        )
                    cand, _ = motion.preview(period)
                    measured = self.position.copy()
                    measured[:6] = self.command[:6] - self.last_feedback_lag_deg
                    try:
                        scale, _ = governor.limit(self.command, cand, measured, period)
                    except TrackingError as exc:
                        self.fault_reason = exc.reason
                        self.shutdown_requested.set()
                        return MotionReceipt(
                            False, tuple(float(v) for v in self.position), total_ticks, total_duration,
                            execution_outcome="partial" if total_ticks > 0 else "none",
                            stop_confirmed=True,
                            requires_operator_recovery=True,
                            reason="tracking_interrupted",
                            diagnostics={"tracking_reason": exc.reason, **exc.details},
                        )
                    applied, done = motion.advance(period * scale)
                    self.command = applied
                    self.position = applied.copy()
                    if self.gripper_min_deg is not None and self.position[6] < self.gripper_min_deg:
                        self.position[6] = self.gripper_min_deg
                    total_ticks += 1
                    total_duration += period
                    if done:
                        break
            return MotionReceipt(
                True, tuple(float(v) for v in self.position), total_ticks, total_duration,
                execution_outcome=None, stop_confirmed=True,
                diagnostics={"waypoints": len(waypoints), "min_phase_scale": governor.minimum_scale},
            )

    def hold(self, duration_s: float, *, gripper_deg: float | None = None) -> MotionReceipt:
        target = self.position.copy()
        if gripper_deg is not None:
            target[6] = float(gripper_deg)
        receipt = self.execute_joint_trajectory([target])
        if not receipt.ok:
            return receipt
        extra_s = max(0.0, float(duration_s) - receipt.duration_s)
        extra_ticks = int(round(extra_s * self.cfg.motion.hz))
        return MotionReceipt(
            True, receipt.measured_deg, receipt.ticks + extra_ticks,
            receipt.duration_s + extra_s, stop_confirmed=True,
            diagnostics={**receipt.diagnostics, "requested_duration_s": duration_s},
        )

    def stop(self, reason: str = "rap_stop") -> dict[str, Any]:
        with self._lock:
            self.command = self.position.copy()
            return {"stopped": True, "reason": reason, "latched_deg": [float(v) for v in self.command]}

    def run_safe_home(
        self,
        *,
        release_gripper: bool = True,
        close_gripper: bool = False,
        preserve_gripper: bool = False,
        phase: str = "return_home",
    ) -> MotionReceipt:
        with self._lock:
            if not self.enabled or self.shutdown_complete.is_set():
                return MotionReceipt(
                    False, tuple(float(v) for v in self.position), 0, 0.0,
                    execution_outcome="none", stop_confirmed=True,
                    requires_operator_recovery=True, reason="hardware_not_enabled",
                )
            if self.homing_fail_reason is not None:
                return MotionReceipt(
                    False, tuple(float(v) for v in self.position), 0, 0.0,
                    execution_outcome="none", stop_confirmed=True,
                    requires_operator_recovery=True, reason=self.homing_fail_reason,
                )
            self.kinematics.plan_front_retreat(
                self.position,
                forward_limit_m=self.cfg.shutdown.front_home_limit_m,
                clearance_m=self.cfg.shutdown.front_home_clearance_m,
            )
            grip_before = float(self.position[6])
            self.position[:6] = 0.0
            self.command[:6] = 0.0
            if close_gripper:
                self.position[6] = 0.0
                self.command[6] = 0.0
            elif not preserve_gripper and release_gripper and grip_before < self.cfg.shutdown.gripper_clamped_threshold_deg:
                rel = opening_to_gripper_deg(self.cfg.shutdown.release_opening)
                self.position[6] = rel
                self.command[6] = rel
            self.shutdown_events.append(f"{phase}_safe_home_completed")
            return MotionReceipt(
                True, tuple(float(v) for v in self.position), 1, 0.033,
                stop_confirmed=True, diagnostics={"method": "forward_checked_safe_home"},
            )

    def safe_shutdown(self, reason: str, *, emergency: bool = False) -> ShutdownReport:
        started = time.monotonic()
        with self._lock:
            if self.shutdown_complete.is_set() and self.shutdown_report is not None:
                return self.shutdown_report

            released = False
            homing: str
            errors: list[str] = []

            if not self.enabled:
                homing = "not_required"
                disable_state = "not_required"
                self.modes = {joint: 0 for joint in JOINTS}
                self.shutdown_events.append("disable_verified_mode0")
            elif emergency:
                self.shutdown_events.append("emergency_skip_home")
                homing = "skipped_emergency"
                if self._is_at_zero():
                    disable_state = "verified_mode0"
                    self.modes = {joint: 0 for joint in JOINTS}
                    self.enabled = False
                    self.shutdown_events.append("disable_verified_mode0")
                else:
                    disable_state = "held_off_zero"
                    self.shutdown_events.append("held_off_zero")
            elif self.homing_fail_reason is not None and not self._is_at_zero():
                homing = "failed"
                errors.append(f"homing: {self.homing_fail_reason}")
                disable_state = "held_off_zero"
                self.shutdown_events.append("held_off_zero")
            else:
                if (
                    self.cfg.shutdown.release_gripper_before_home
                    and self.position[6] < self.cfg.shutdown.gripper_clamped_threshold_deg
                ):
                    release_deg = opening_to_gripper_deg(self.cfg.shutdown.release_opening)
                    self.position[6] = release_deg
                    self.command[6] = release_deg
                    released = True
                    self.shutdown_events.append("release_gripper_before_home")
                self.kinematics.plan_front_retreat(
                    self.position,
                    forward_limit_m=self.cfg.shutdown.front_home_limit_m,
                    clearance_m=self.cfg.shutdown.front_home_clearance_m,
                )
                self.position[:] = 0.0
                self.command[:] = 0.0
                homing = "completed"
                self.shutdown_events.append("shutdown_home_completed")
                disable_state = "verified_mode0"
                self.modes = {joint: 0 for joint in JOINTS}
                self.enabled = False
                self.shutdown_events.append("disable_verified_mode0")

            report = ShutdownReport(
                reason=reason,
                homing=homing,  # type: ignore[arg-type]
                gripper_released=released,
                disable=disable_state,  # type: ignore[arg-type]
                verified_modes=dict(self.modes),
                errors=tuple(errors),
                elapsed_s=round(time.monotonic() - started, 4),
            )
            self.shutdown_report = report
            self.shutdown_complete.set()
            return report

    def close(self) -> None:
        self.safe_shutdown("close")
