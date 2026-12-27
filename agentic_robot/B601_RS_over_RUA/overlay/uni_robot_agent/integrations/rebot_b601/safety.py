"""Pure-logic B601-RS safety primitives modeled after Evo-RLT production guards.

Zero CAN, camera, or motor-driver dependencies so every guard can be unit-tested offline.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import signal
import threading
import time
from typing import Literal

import numpy as np

from .config import (
    FIRMWARE_LIMIT_TORQUE_NM,
    GRIPPER_MIT_TORQUE_LIMIT_NM,
    JOINTS,
    ThermalConfig,
    TrackingConfig,
)

# RobStride type-2 position feedback spans 720 deg across 65535 intervals.
ENCODER_POSITION_HALF_STEP_DEG: float = 720.0 / 65535.0

ZERO_PRECISION_DEG: float = 3.0
ZERO_SPEED_DEG_S: float = 2.0
ZERO_NO_PROGRESS_S: float = 2.0
ZERO_MIN_PROGRESS_DEG: float = 0.1
ZERO_MAX_REFINEMENT_S: float = 10.0

# RobStride encodes negative t_mos (-20 C = -200) as uint16 / 10 (6533.6 C).
UNSIGNED_INT16_NEG_MIN_C: float = 3276.8
UNSIGNED_INT16_MAX_C: float = 6553.6

_SHUTDOWN_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT")
    if hasattr(signal, name)
)
_SHIELD_LOCK = threading.Lock()
_SHIELD_ACTIVE = False


class SafetyError(RuntimeError):
    """Base error for B601 safety violations."""


class TrackingError(SafetyError):
    """Raised when feedback diverges past the hard tracking or lag budget."""

    def __init__(self, reason: str, **details) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details


class HomingTimeout(BaseException):
    """Penetrates ordinary Exception handlers during signal-bounded homing."""


@dataclass(frozen=True)
class ThermalStatus:
    peak_c: float
    action: Literal["ok", "auto_home", "emergency_disable"]
    valid_readings: dict[str, float]
    compat_readings: dict[str, float]
    peak_joint: str | None = None
    raw_action: Literal["ok", "auto_home", "emergency_disable"] = "ok"
    consecutive_over_limit: int = 0
    glitch_readings: dict[str, float] = field(default_factory=dict)


class ThermalGuard:
    """Debounced CAN/SDK temperature monitor filtering -20 C sentinels and transient glitches."""

    def __init__(self, cfg: ThermalConfig | None = None) -> None:
        self.cfg = cfg or ThermalConfig()
        self._auto_home_streak = 0
        self._emergency_streak = 0
        self._glitch_streak = 0
        self._last_peak_c = 0.0
        self._last_peak_joint: str | None = None

    def reset_debounce(self) -> None:
        self._auto_home_streak = 0
        self._emergency_streak = 0
        self._glitch_streak = 0

    def _partition(self, sdk_temps: Mapping[str, float], can_temps: Mapping[str, float] | None = None) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        valid: dict[str, float] = {}
        compat: dict[str, float] = {}
        glitch: dict[str, float] = {}
        for source_name, table in (("sdk", sdk_temps), ("can", can_temps or {})):
            for joint, value in table.items():
                temp = float(value)
                if not math.isfinite(temp):
                    raise SafetyError(f"Non-finite temperature reading for {source_name}:{joint}")
                key = f"{source_name}:{joint}"
                if temp < 0.0:
                    compat[key] = temp
                elif UNSIGNED_INT16_NEG_MIN_C <= temp <= UNSIGNED_INT16_MAX_C:
                    compat[key] = round(temp - UNSIGNED_INT16_MAX_C, 3)
                elif temp > self.cfg.max_plausible_c:
                    glitch[key] = temp
                else:
                    valid[key] = temp
        return valid, compat, glitch

    def _classify(self, peak: float) -> Literal["ok", "auto_home", "emergency_disable"]:
        if peak >= self.cfg.hard_disable_c:
            return "emergency_disable"
        if peak >= self.cfg.auto_home_c:
            return "auto_home"
        return "ok"

    def evaluate(self, sdk_temps: Mapping[str, float], can_temps: Mapping[str, float] | None = None) -> ThermalStatus:
        valid, compat, glitch = self._partition(sdk_temps, can_temps)
        if not valid:
            if glitch:
                raise SafetyError(f"Only implausible motor temperature readings (> {self.cfg.max_plausible_c} C): {glitch}")
            raise SafetyError("No valid non-negative motor temperature readings available")
        peak_key, peak = max(valid.items(), key=lambda kv: kv[1])
        raw_action = self._classify(peak)
        return ThermalStatus(peak_c=peak, action=raw_action, valid_readings=valid, compat_readings=compat,
                             peak_joint=peak_key, raw_action=raw_action,
                             consecutive_over_limit=0 if raw_action == "ok" else 1, glitch_readings=glitch)

    def evaluate_debounced(self, sdk_temps: Mapping[str, float], can_temps: Mapping[str, float] | None = None) -> ThermalStatus:
        valid, compat, glitch = self._partition(sdk_temps, can_temps)
        self._glitch_streak = (self._glitch_streak + 1) if glitch else 0
        if valid:
            peak_key, peak = max(valid.items(), key=lambda kv: kv[1])
            self._last_peak_c = peak
            self._last_peak_joint = peak_key
            raw_action = self._classify(peak)
            self._auto_home_streak = (self._auto_home_streak + 1) if peak >= self.cfg.auto_home_c else 0
            self._emergency_streak = (self._emergency_streak + 1) if peak >= self.cfg.hard_disable_c else 0
            if self._emergency_streak >= self.cfg.debounce_frames:
                action: Literal["ok", "auto_home", "emergency_disable"] = "emergency_disable"
            elif self._auto_home_streak >= self.cfg.debounce_frames or self._glitch_streak >= self.cfg.debounce_frames:
                action = "auto_home"
            else:
                action = "ok"
            streak = max(self._emergency_streak, self._auto_home_streak, self._glitch_streak)
        elif glitch:
            peak = self._last_peak_c
            peak_key = self._last_peak_joint
            raw_action = "auto_home"
            action = "auto_home" if self._glitch_streak >= self.cfg.debounce_frames else "ok"
            streak = self._glitch_streak
        else:
            raise SafetyError("No valid non-negative motor temperature readings available")
        return ThermalStatus(peak_c=peak, action=action, valid_readings=valid, compat_readings=compat,
                             peak_joint=peak_key, raw_action=raw_action,
                             consecutive_over_limit=streak, glitch_readings=glitch)

    def startup_allowed(
        self,
        sdk_temps: Mapping[str, float],
        can_temps: Mapping[str, float] | None = None,
    ) -> bool:
        return self.evaluate(sdk_temps, can_temps).peak_c < self.cfg.startup_max_c


class CoordinatedTarget:
    """Synchronized multi-axis linear interpolation respecting per-joint speed limits."""

    def __init__(
        self,
        start: Sequence[float],
        target: Sequence[float],
        speeds: Sequence[float],
    ) -> None:
        self.start = np.asarray(start, dtype=np.float64).copy()
        self.target = np.asarray(target, dtype=np.float64).copy()
        rates = np.asarray(speeds, dtype=np.float64)
        if (
            self.start.shape != (7,)
            or self.target.shape != (7,)
            or rates.shape != (7,)
            or not np.isfinite([self.start, self.target, rates]).all()
            or np.any(rates <= 0.0)
        ):
            raise ValueError("Seven finite joint targets and positive speed limits required")
        self.duration_s = max(1e-12, float(np.max(np.abs(self.target - self.start) / rates)))
        self.elapsed_s = 0.0
        self.ticks = 0

    def preview(self, dt: float) -> tuple[np.ndarray, bool]:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Elapsed time must be finite and positive")
        elapsed = self.elapsed_s + dt
        done = self.duration_s - elapsed <= 1e-9
        if done:
            return self.target.copy(), True
        return self.start + (self.target - self.start) * (elapsed / self.duration_s), False

    def advance(self, dt: float) -> tuple[np.ndarray, bool]:
        target, done = self.preview(dt)
        self.elapsed_s += dt
        self.ticks += 1
        return target, done


class TrackingGovernor:
    """Feedback-aware reference advancement with soft slowdown and hard envelope."""

    def __init__(self, cfg: TrackingConfig | None = None, *, arm_speed_deg_s: float = 45.0) -> None:
        self.cfg = cfg or TrackingConfig()
        self.arm_speed_deg_s = float(arm_speed_deg_s)
        self.wait_s = 0.0
        self.minimum_scale = 1.0
        self.limiting_joints: list[int] = []

    def start_sample(self) -> None:
        self.wait_s = 0.0
        self.minimum_scale = 1.0
        self.limiting_joints = []

    def check_hold(self, command: Sequence[float], measured: Sequence[float]) -> np.ndarray:
        cmd = np.asarray(command, dtype=np.float64)
        meas = np.asarray(measured, dtype=np.float64)
        if cmd.shape != (7,) or meas.shape != (7,) or not np.isfinite(cmd).all() or not np.isfinite(meas).all():
            raise TrackingError("invalid_command_or_feedback")
        error = np.abs(cmd[:6] - meas[:6])
        over = np.flatnonzero(error > self.cfg.hard_error_deg)
        if over.size > 0:
            raise TrackingError(
                "hard_tracking_envelope_exceeded",
                limiting_joints=over.tolist(),
                arm_error_deg=error.tolist(),
                threshold_deg=self.cfg.hard_error_deg,
            )
        return error

    def limit(
        self,
        command: Sequence[float],
        candidate: Sequence[float],
        measured: Sequence[float],
        dt: float,
        *,
        elapsed_s: float | None = None,
    ) -> tuple[float, bool]:
        cmd = np.asarray(command, dtype=np.float64)
        cand = np.asarray(candidate, dtype=np.float64)
        meas = np.asarray(measured, dtype=np.float64)
        error = self.check_hold(cmd, meas)
        if cand.shape != (7,) or not np.isfinite(cand).all() or not math.isfinite(dt) or dt <= 0.0:
            raise TrackingError("invalid_candidate_or_dt")
        elapsed = dt if elapsed_s is None else float(elapsed_s)
        if not math.isfinite(elapsed) or elapsed < dt:
            raise TrackingError("invalid_elapsed_time")

        delta = cand[:6] - cmd[:6]
        proposed_error = np.abs(cand[:6] - meas[:6])
        bounds = np.ones(6, dtype=np.float64)
        soft_span = self.cfg.hard_error_deg - self.cfg.soft_error_deg
        nominal_step = self.arm_speed_deg_s * dt
        for j in range(6):
            if proposed_error[j] > self.cfg.soft_error_deg and proposed_error[j] > error[j] + 1e-12:
                headroom = max(0.0, self.cfg.hard_error_deg - error[j])
                allowed = headroom * nominal_step / (soft_span + nominal_step)
                if abs(delta[j]) > 1e-12:
                    bounds[j] = min(1.0, allowed / abs(delta[j]))

        scale = float(np.min(bounds))
        limited = scale < 1.0 - 1e-9
        self.limiting_joints = np.flatnonzero((bounds < 1.0 - 1e-9) & (bounds <= scale + 1e-9)).tolist()
        self.minimum_scale = min(self.minimum_scale, scale)
        self.wait_s += elapsed - dt * scale
        if self.wait_s >= self.cfg.max_wait_s - 1e-9:
            raise TrackingError(
                "lag_wait_budget_exhausted",
                waiting_s=self.wait_s,
                limiting_joints=self.limiting_joints,
                arm_error_deg=error.tolist(),
                phase_scale=scale,
            )
        return scale, limited


class ZeroGripperServo:
    """Bounded anti-windup PI correction used only during zero-return refinement."""

    def __init__(self) -> None:
        self.integral = 0.0
        self.command_time: float | None = None
        self.observation: tuple[float, float] | None = None
        self.best_error: float | None = None
        self.progress_time: float | None = None
        self.last: dict[str, float | None] = {}

    def correct(
        self,
        native_torque: float,
        target_rad: float,
        position_rad: float,
        velocity_rad_s: float,
        limit_nm: float,
        now: float,
    ) -> float:
        values = (native_torque, target_rad, position_rad, velocity_rad_s, limit_nm, now)
        if not all(math.isfinite(v) for v in values) or limit_nm <= 0.0:
            raise ValueError("Invalid gripper zero-servo feedback or torque limit")
        if target_rad != 0.0:
            raise ValueError("Zero refinement must not change the calibrated zero target")

        error = -position_rad
        dt = None if self.command_time is None else now - self.command_time
        self.command_time = now
        if dt is not None and (dt <= 0.0 or dt > 0.1):
            self.integral = 0.0
        if self.integral * error < 0.0:
            self.integral = 0.0
        if dt is not None and 0.0 < dt <= 0.1:
            increment = max(-0.2 * dt, min(0.2 * dt, 6.0 * error * dt))
            candidate = max(-limit_nm, min(limit_nm, self.integral + increment))
            total = native_torque + candidate
            if abs(total) <= limit_nm or total * increment < 0.0:
                self.integral = candidate

        command = max(-limit_nm, min(limit_nm, native_torque + self.integral))
        self.last = {
            "target_physical_deg": 0.0,
            "measured_physical_deg": math.degrees(position_rad),
            "velocity_deg_s": math.degrees(velocity_rad_s),
            "native_torque_nm": native_torque,
            "integral_torque_nm": self.integral,
            "commanded_torque_nm": command,
            "torque_limit_nm": limit_nm,
            "control_dt_s": dt,
        }
        return command

    def observe(self, position_deg: float, now: float, tolerance_deg: float = ZERO_PRECISION_DEG) -> dict:
        if not all(math.isfinite(v) for v in (position_deg, now, tolerance_deg)) or tolerance_deg <= 0.0:
            raise ValueError("Invalid zero-arrival feedback")
        speed = None
        if self.observation is not None:
            before, stamp = self.observation
            dt = now - stamp
            if 0.0 < dt <= 0.1:
                speed = abs(position_deg - before) / dt
        self.observation = (position_deg, now)
        error = abs(position_deg)
        if self.best_error is None or error <= self.best_error - ZERO_MIN_PROGRESS_DEG:
            self.best_error = error
            self.progress_time = now
        no_progress = now - (self.progress_time if self.progress_time is not None else now)
        return {
            "stationary": speed is not None and speed <= ZERO_SPEED_DEG_S,
            "stalled": error > tolerance_deg and no_progress >= ZERO_NO_PROGRESS_S,
            "speed_deg_s": speed,
            "best_error_deg": self.best_error,
            "no_progress_s": no_progress,
        }


def normalize_measured_boundary(
    physical_deg: Sequence[float],
    limits_deg: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Map only a 1-code encoder boundary overshoot (720/65535 deg) onto the real bound."""
    measured = np.asarray(physical_deg, dtype=np.float64).copy()
    bounds = np.asarray(limits_deg, dtype=np.float64)
    if (
        measured.shape != (7,)
        or bounds.shape != (7, 2)
        or not np.isfinite(measured).all()
        or not np.isfinite(bounds).all()
    ):
        raise ValueError("Invalid measured pose or joint limits")
    eps = 1e-9
    low_snap = (measured < bounds[:, 0]) & (measured >= bounds[:, 0] - ENCODER_POSITION_HALF_STEP_DEG - eps)
    high_snap = (measured > bounds[:, 1]) & (measured <= bounds[:, 1] + ENCODER_POSITION_HALF_STEP_DEG + eps)
    measured[low_snap] = bounds[low_snap, 0]
    measured[high_snap] = bounds[high_snap, 1]
    return measured


def estimate_mit_torque(
    target_pos_rad: float,
    target_vel_rad_s: float,
    kp: float,
    kd: float,
    ff_nm: float,
    measured_pos_rad: float,
    measured_vel_rad_s: float,
) -> float:
    """Estimate native P+D+FF motor torque without altering the command."""
    values = (target_pos_rad, target_vel_rad_s, kp, kd, ff_nm, measured_pos_rad, measured_vel_rad_s)
    if not all(math.isfinite(v) for v in values) or min(kp, kd) < 0.0:
        raise SafetyError("Invalid MIT command or feedback values")
    return kp * (target_pos_rad - measured_pos_rad) + kd * (target_vel_rad_s - measured_vel_rad_s) + ff_nm


def validate_mit_torque(
    joint: str,
    target_pos_rad: float,
    target_vel_rad_s: float,
    kp: float,
    kd: float,
    ff_nm: float,
    measured_pos_rad: float,
    measured_vel_rad_s: float,
    *,
    limit_nm: float | None = None,
) -> float:
    """Reject estimated MIT packets exceeding joint firmware/software torque bounds."""
    if joint not in JOINTS:
        raise SafetyError(f"Unknown joint name: {joint}")
    estimated = estimate_mit_torque(
        target_pos_rad, target_vel_rad_s, kp, kd, ff_nm, measured_pos_rad, measured_vel_rad_s
    )
    bound = (
        limit_nm
        if limit_nm is not None
        else (GRIPPER_MIT_TORQUE_LIMIT_NM if joint == "gripper" else FIRMWARE_LIMIT_TORQUE_NM[joint])
    )
    if abs(estimated) > bound:
        raise SafetyError(
            f"{joint}: estimated MIT torque {estimated:.2f} Nm exceeds limit {bound:.2f} Nm"
        )
    return estimated


@contextmanager
def protect_shutdown_cleanup(
    *,
    reraise_keyboard_interrupt: bool = False,
    on_defer: Callable[[], None] | None = None,
):
    """Defer terminal interrupt signals on the main thread during homing/disable."""
    global _SHIELD_ACTIVE
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    with _SHIELD_LOCK:
        if _SHIELD_ACTIVE:
            yield
            return
        _SHIELD_ACTIVE = True

    interrupted = False
    last_notice = 0.0

    def _shield(_signum, _frame):
        nonlocal interrupted, last_notice
        interrupted = True
        now = time.monotonic()
        if on_defer is not None and now - last_notice >= 1.0:
            last_notice = now
            on_defer()

    previous = {sig: signal.signal(sig, _shield) for sig in _SHUTDOWN_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        with _SHIELD_LOCK:
            _SHIELD_ACTIVE = False
    if reraise_keyboard_interrupt and interrupted:
        raise KeyboardInterrupt("Interrupted during B601 homing")


@contextmanager
def homing_deadline(seconds: float):
    """Linux main-thread SIGALRM hard deadline for bounded native homing."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        raise SafetyError("Bounded B601 homing requires the Linux main thread")
    if any(signal.getitimer(signal.ITIMER_REAL)):
        raise SafetyError("Cannot replace an active process alarm during homing")

    def _expired(*_args):
        raise HomingTimeout(f"Native homing exceeded {seconds:g}s")

    previous = signal.signal(signal.SIGALRM, _expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)
