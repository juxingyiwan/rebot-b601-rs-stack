"""Real B601-RS SocketCAN driver with native Evo-RLT safety lifecycle.

Implements zero-jump per-motor MIT enable (no gripper zero-gate block), startup
auto-home with front-plane retreat and PI gripper refinement, 30 Hz held-target servo
with TrackingGovernor and two-stage ThermalGuard, signal-shielded shutdown with
optional in-place gripper release, and verified mode=0 disable across all 7 axes.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
import fcntl
import importlib
import logging
import math
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any

import numpy as np

from ..config import (
    DEFAULT_MIT_KD,
    DEFAULT_MIT_KP,
    DIRECTIONS,
    JOINTS,
    StationConfig,
)
from ..kinematics import B601Kinematics, opening_to_gripper_deg
from ..safety import (
    UNSIGNED_INT16_MAX_C,
    UNSIGNED_INT16_NEG_MIN_C,
    ZERO_PRECISION_DEG,
    CoordinatedTarget,
    HomingTimeout,
    SafetyError,
    ThermalGuard,
    TrackingError,
    TrackingGovernor,
    ZeroGripperServo,
    homing_deadline,
    normalize_measured_boundary,
    protect_shutdown_cleanup,
    validate_mit_torque,
)
from .cameras import DualUSBCameras
from .identity import clear_disabled_startup_faults, verify_can_identity
from .protocol import HardwareSnapshot, MotionReceipt, ShutdownReport

logger = logging.getLogger(__name__)
_ROBSTRIDE_MECH_POS_PARAM = 0x7019


def _build_managed_follower_class(hw: Any, base_cls: type) -> type:
    """Wrap follower class to forbid mid-air SDK disable and filter thermal reads."""

    class ManagedFollower(base_cls):
        def _check_motor_temperatures(
            self,
            alarm_threshold_c: float,
            overheat_threshold_c: float,
            context: str = "",
        ) -> dict[str, float]:
            # ThermalGuard in RealB601Hardware._servo_loop is the single debounced source of truth.
            del alarm_threshold_c, overheat_threshold_c, context
            return {}

        def _read_motor_temperatures(self) -> dict[str, float]:
            # Never allow third-party safe_zero() to abort or cut torque mid-homing.
            if hw._in_homing:
                return {}
            raw = super()._read_motor_temperatures()
            filtered: dict[str, float] = {}
            max_c = float(hw.cfg.thermal.max_plausible_c)
            for name, value in (raw or {}).items():
                temp = float(value)
                if math.isfinite(temp) and 0.0 <= temp <= max_c:
                    filtered[name] = temp
            return filtered

        def disable_torque(self) -> None:
            logger.error("Blocked direct SDK disable_torque() call to prevent mid-air drop")
            raise SafetyError(
                "Direct SDK disable_torque is forbidden; RealB601Hardware owns verified shutdown disable"
            )

        def mit_output_torque_limit(self, motor, pos_target):
            native = super().mit_output_torque_limit(motor, pos_target)
            homing_servo = getattr(self, "_homing_zero_servo", None)
            servo = homing_servo if homing_servo is not None else hw._zero_servo
            if servo is None or native is None:
                return native
            motors = getattr(self, "motors", None)
            if isinstance(motors, dict) and "gripper" in motors and motor is not motors["gripper"]:
                return native
            state = motor.get_state()
            if state is None:
                return native
            torque_cap = float(getattr(self.config, "gripper_mit_torque_limit", 3.5))
            if homing_servo is not None:
                hold_cap = float(getattr(self.config, "gripper_mit_hold_torque_limit", 1.0))
                limit = min(hold_cap, torque_cap)
            else:
                limit = torque_cap
            return servo.correct(
                float(native), float(pos_target), float(state.pos), float(state.vel), limit, time.monotonic()
            )

    return ManagedFollower


class _HomingFeedbackBridge:
    """Adapter exposing RealB601Hardware polling as a FeedbackMonitor for external homing."""

    def __init__(self, hw: RealB601Hardware) -> None:
        self.hw = hw
        self.robot = hw._robot
        self.error: str | None = None
        self.permanent_error: str | None = None
        self.fault_kind: str | None = None
        self.shutdown_only = False
        self._shutdown_home_authorized = False

    def _read(self) -> tuple[np.ndarray, dict[str, Any]]:
        snap = self.hw._poll_snapshot()
        if snap.temperature_max_c >= self.hw.cfg.thermal.auto_home_c:
            logger.warning(
                "b601 continuing external homing at peak_temp_c=%.1f (never disabling mid-air)",
                snap.temperature_max_c,
            )
        return (
            np.asarray(snap.physical_deg, dtype=np.float32),
            {
                "feedback_age_max": 0.0,
                "temperature_max": float(snap.temperature_max_c),
                "motor_temperature_c": dict(snap.motor_temperature_c),
            },
        )

    def snapshot(self) -> tuple[np.ndarray, dict[str, Any]]:
        return self._read()

    def refresh_disabled(self) -> tuple[np.ndarray, dict[str, Any]]:
        return self._read()


def _extract_robstride_mode(state: Any) -> int | None:
    if state is None:
        return None
    arb_id = getattr(state, "arbitration_id", None)
    if not isinstance(arb_id, int) or arb_id <= 0:
        return None
    if ((arb_id >> 24) & 0x1F) != 2:
        return None
    return (arb_id >> 22) & 0x3


def _request_motor_feedback(motor: Any) -> None:
    active_report = getattr(motor, "robstride_set_active_report", None)
    if callable(active_report):
        active_report(True)
    else:
        motor.request_feedback()


class RealB601Hardware:
    """Thread-safe B601-RS hardware owner designed for Linux main-thread shutdown."""

    is_fake = False

    def __init__(self, cfg: StationConfig) -> None:
        self.cfg = cfg
        self.kinematics = B601Kinematics(tcp=cfg.tcp, limits_deg=cfg.limits_deg)
        self.thermal = ThermalGuard(cfg.thermal)
        self.directions = np.asarray(DIRECTIONS, dtype=np.float64)
        self.limits = np.asarray(cfg.limits_deg, dtype=np.float64)
        self.speeds = np.array(
            [cfg.motion.arm_speed_deg_s] * 6 + [cfg.motion.gripper_speed_deg_s],
            dtype=np.float64,
        )
        self.cameras = DualUSBCameras(cfg.cameras)

        self._lock = threading.RLock()
        self._lock_stack: ExitStack | None = None
        self._robot: Any = None
        self._servo_thread: threading.Thread | None = None
        self._stop_servo = threading.Event()
        self._pending: queue.Queue[tuple[np.ndarray, threading.Event, dict]] = queue.Queue(maxsize=1)
        self._command_phys: np.ndarray | None = None
        self._last_snapshot: HardwareSnapshot | None = None
        self._enabled = False
        self._ever_enabled = False
        self._emergency_disable = False
        self._in_homing = False
        self._zero_servo: ZeroGripperServo | None = None
        self._gravity_model: Any = None
        self._mit_kp_arm = np.array(
            [float(DEFAULT_MIT_KP.get(j, 50.0)) for j in JOINTS[:6]],
            dtype=np.float64,
        )

        self.shutdown_requested = threading.Event()
        self.shutdown_complete = threading.Event()
        self.shutdown_report: ShutdownReport | None = None
        self.fault_reason: str | None = None
        self.fault_diagnostics: dict[str, Any] = {}
        self.enabled_at_monotonic: float | None = None
        self.last_homing_result: dict[str, Any] = {}
        self.preflight_latched_faults: dict[str, dict[str, int]] = {}
        self.cleared_startup_fault_motors: list[int] = []

    def _acquire_locks(self) -> None:
        import os
        import tempfile

        canonical = Path(tempfile.gettempdir()) / f"rebot-b601-{self.cfg.can_channel}.lock"
        env_lock = os.environ.get("B601_CAN_LOCK_PATH", "").strip()
        lock_targets: list[Path] = []
        if env_lock:
            env_path = Path(env_lock).expanduser()
            lock_targets.append(env_path / canonical.name if env_path.is_dir() else env_path)
        else:
            lock_targets.append(canonical)
        for raw_path in self.cfg.lock_paths:
            candidate = Path(raw_path).expanduser()
            if candidate.resolve() not in {p.resolve() for p in lock_targets}:
                lock_targets.append(candidate)
        stack = ExitStack()
        for path in lock_targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                stack.close()
                raise RuntimeError(f"Hardware locked by another process: {path}") from exc
        self._lock_stack = stack

    def open_observation(self) -> None:
        """Verify CAN identity, disabled health, firmware limits, and cameras without enabling."""
        self._acquire_locks()
        try:
            preflight = verify_can_identity(self.cfg, check_firmware_limits=True)
            self.preflight_latched_faults = dict(preflight.get("latched_faults", {}))
            self.cameras.open()
            self._init_robot_handle()
            self._last_snapshot = self._poll_snapshot()
        except BaseException:
            self._close_robot_handles()
            self.cameras.close()
            if self._lock_stack is not None:
                self._lock_stack.close()
                self._lock_stack = None
            raise

    def _init_robot_handle(self) -> None:
        from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig

        hw = self
        follower_cfg = SeeedB601RSFollowerConfig(
            port=self.cfg.can_channel,
            can_adapter="socketcan",
            id=self.cfg.robot_id,
            cameras={},
            calibration_dir=Path(self.cfg.calibration_dir),
        )
        for idx, joint in enumerate(JOINTS):
            follower_cfg.joint_limits[joint] = tuple(self.cfg.limits_deg[idx])
        follower_cfg.temp_alarm_threshold_c = self.cfg.thermal.auto_home_c
        follower_cfg.temp_overheat_threshold_c = self.cfg.thermal.hard_disable_c
        follower_cfg.temp_emergency_disable_threshold_c = max(135.0, self.cfg.thermal.hard_disable_c + 10.0)

        ManagedFollower = _build_managed_follower_class(hw, SeeedB601RSFollower)

        from motorbridge import Controller as MotorBridgeController

        robot = ManagedFollower(follower_cfg)
        robot.bus = MotorBridgeController(channel=self.cfg.can_channel)
        robot._add_motors_to_bus()
        robot._build_gravity_pairing()
        mit_kp = getattr(robot.config, "mit_kp", None) or {}
        self._mit_kp_arm = np.array(
            [float(mit_kp.get(j, DEFAULT_MIT_KP.get(j, 50.0))) for j in JOINTS[:6]],
            dtype=np.float64,
        )
        if self.cfg.motion.gravity_sag_compensation:
            from lerobot_robot_seeed_b601.gravity import load_dynamics_model

            self._gravity_model = load_dynamics_model(urdf_path=robot.config.gravity_urdf_path)
        self._robot = robot

    def _close_robot_handles(self) -> list[str]:
        errors: list[str] = []
        robot = self._robot
        if robot is None:
            return errors
        for joint, motor in list(getattr(robot, "motors", {}).items()):
            try:
                motor.close()
            except Exception as exc:
                errors.append(f"{joint}.close(): {exc}")
        bus = getattr(robot, "bus", None)
        if bus is not None:
            try:
                bus.close()
            except Exception as exc:
                errors.append(f"bus.close(): {exc}")
            robot.bus = None
        self._robot = None
        return errors

    def _read_motor_pos_rad(self, motor: Any, bus: Any) -> float | None:
        for attempt in range(2):
            try:
                _request_motor_feedback(motor)
                time.sleep(0.005)
                bus.poll_feedback_once()
            except Exception:
                pass
            state = motor.get_state()
            pos = getattr(state, "pos", None) if state is not None else None
            if isinstance(pos, (int, float)) and math.isfinite(float(pos)):
                return float(pos)
            if attempt == 0:
                time.sleep(0.01)
        read_param = getattr(motor, "robstride_get_param_f32", None)
        if callable(read_param):
            for _ in range(3):
                try:
                    pos = read_param(_ROBSTRIDE_MECH_POS_PARAM, 150)
                    if isinstance(pos, (int, float)) and math.isfinite(float(pos)):
                        return float(pos)
                except Exception:
                    pass
                time.sleep(0.01)
        return None

    def _poll_snapshot(self) -> HardwareSnapshot:
        robot = self._robot
        if robot is None or getattr(robot, "bus", None) is None:
            raise SafetyError("B601 bus is not connected")
        bus = robot.bus
        motors = robot.motors
        states: dict[str, Any] = {}
        all_ready = False
        if self._enabled:
            bus.poll_feedback_once()
            states = {joint: motors[joint].get_state() for joint in JOINTS}
            all_ready = all(
                s is not None and math.isfinite(float(s.pos)) for s in states.values()
            )
        if not all_ready:
            for attempt in range(10):
                for motor in motors.values():
                    _request_motor_feedback(motor)
                time.sleep(0.01)
                bus.poll_feedback_once()
                states = {joint: motors[joint].get_state() for joint in JOINTS}
                all_ready = all(
                    s is not None and math.isfinite(float(s.pos)) for s in states.values()
                )
                if all_ready:
                    break
                if attempt < 9:
                    time.sleep(0.02)

        phys = []
        sdk_temps: dict[str, float] = {}
        can_temps: dict[str, float] = {}
        modes: dict[str, int] = {}
        torques: dict[str, float] = {}
        for joint in JOINTS:
            state = states.get(joint)
            if state is None or not math.isfinite(float(state.pos)):
                raise SafetyError(f"{joint}: missing fresh motor feedback")
            phys.append(math.degrees(float(state.pos)))
            t_val = getattr(state, "t_mos", getattr(state, "temp_c", getattr(state, "temperature", None)))
            if t_val is not None:
                sdk_temps[joint] = float(t_val)
                can_temps[joint] = float(t_val)
            torq_val = getattr(state, "torq", getattr(state, "torque", None))
            if torq_val is not None:
                torq_f = float(torq_val)
                if math.isfinite(torq_f):
                    torques[joint] = round(torq_f, 3)
            mode = _extract_robstride_mode(state)
            if mode is not None:
                modes[joint] = mode

        valid_vals: list[float] = []
        compat_readings: dict[str, float] = {}
        for joint, temp in sdk_temps.items():
            if not math.isfinite(temp):
                raise SafetyError(f"Non-finite temperature reading for sdk:{joint}")
            if temp < 0.0:
                compat_readings[f"sdk:{joint}"] = temp
            elif UNSIGNED_INT16_NEG_MIN_C <= temp <= UNSIGNED_INT16_MAX_C:
                compat_readings[f"sdk:{joint}"] = round(temp - UNSIGNED_INT16_MAX_C, 3)
            elif temp <= self.cfg.thermal.max_plausible_c:
                valid_vals.append(temp)
        peak_c = max(valid_vals) if valid_vals else (self._last_snapshot.temperature_max_c if self._last_snapshot is not None else 0.0)
        norm_phys = normalize_measured_boundary(phys, self.cfg.limits_deg)
        return HardwareSnapshot(
            physical_deg=tuple(float(v) for v in norm_phys),
            motor_temperature_c=sdk_temps,
            can_motor_temperature_c=can_temps,
            temperature_max_c=peak_c,
            temperature_compat_c=compat_readings,
            modes=modes,
            motor_torque_nm=torques,
            captured_wall_s=time.time(),
        )

    def _enable_without_zero_gate(self) -> None:
        """Switch to MIT, hold measured angles (damping on gripper), and enable per-motor."""
        from motorbridge import Mode

        robot = self._robot
        bus = robot.bus
        motors = robot.motors
        bus.disable_all()
        for motor in motors.values():
            for attempt in range(10):
                try:
                    motor.ensure_mode(Mode.MIT)
                    break
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(0.01)

        measured_rad: dict[str, float | None] = {}
        for joint, motor in motors.items():
            pos_rad = self._read_motor_pos_rad(motor, bus)
            if joint != "gripper" and pos_rad is None:
                raise SafetyError(f"{joint}: cannot read disabled angle before MIT enable")
            measured_rad[joint] = pos_rad

        init_deg = [
            math.degrees(measured_rad[j]) if measured_rad[j] is not None else 0.0
            for j in JOINTS
        ]
        self._command_phys = np.asarray(
            normalize_measured_boundary(init_deg, self.cfg.limits_deg), dtype=np.float64
        )
        enabled_motors: list[Any] = []
        try:
            mit_kp = getattr(robot.config, "mit_kp", None) or {}
            mit_kd = getattr(robot.config, "mit_kd", None) or {}
            for joint, motor in motors.items():
                pos_rad = measured_rad[joint]
                kp = float(mit_kp.get(joint, DEFAULT_MIT_KP.get(joint, 50.0)))
                kd = float(mit_kd.get(joint, DEFAULT_MIT_KD.get(joint, 4.0)))
                for attempt in range(3):
                    try:
                        if joint == "gripper":
                            motor.send_mit(0.0, 0.0, 0.0, 1.5, 0.0)
                        elif pos_rad is not None:
                            motor.send_mit(pos_rad, 0.0, kp, kd, 0.0)
                        motor.enable()
                        enabled_motors.append(motor)
                        if joint == "gripper":
                            motor.send_mit(0.0, 0.0, 0.0, 1.5, 0.0)
                        elif pos_rad is not None:
                            motor.send_mit(pos_rad, 0.0, kp, kd, 0.0)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(0.01)
        except BaseException:
            for motor in reversed(enabled_motors):
                try:
                    motor.disable()
                except Exception:
                    pass
            try:
                bus.disable_all()
            except Exception:
                pass
            raise
        time.sleep(0.01)
        bus.poll_feedback_once()

    def _gravity_sag_trim_deg(self, target_phys_deg: np.ndarray) -> np.ndarray:
        if (
            not self.cfg.motion.gravity_sag_compensation
            or self._in_homing
            or self._gravity_model is None
        ):
            return np.zeros(6, dtype=np.float64)
        alpha = float(np.clip(max(abs(target_phys_deg[1]), abs(target_phys_deg[2])) / 10.0, 0.0, 1.0))
        if alpha <= 0.0:
            return np.zeros(6, dtype=np.float64)
        from lerobot_robot_seeed_b601.gravity import compute_generalized_gravity

        tau = compute_generalized_gravity(
            model=self._gravity_model, q=np.deg2rad(target_phys_deg[:6])
        )[:6]
        limit = float(self.cfg.motion.gravity_sag_max_deg)
        return alpha * np.clip(np.rad2deg(tau / self._mit_kp_arm), -limit, limit)

    def _send_physical(self, target_phys_deg: np.ndarray) -> None:
        robot = self._robot
        send_phys = target_phys_deg.copy()
        send_phys[:6] = np.clip(
            send_phys[:6] + self._gravity_sag_trim_deg(target_phys_deg),
            self.limits[:6, 0],
            self.limits[:6, 1],
        )
        raw = send_phys / self.directions
        action = {f"{joint}.pos": float(raw[idx]) for idx, joint in enumerate(JOINTS)}
        robot.send_action(action)
        self._command_phys = target_phys_deg.copy()

    def _run_external_homing_script(self, *, phase: str) -> dict[str, Any]:
        """Delegate homing to the configured external startup_home module."""
        client_dir = Path(str(self.cfg.shutdown.homing_client_dir)).expanduser().resolve()
        if any(signal.getitimer(signal.ITIMER_REAL)):
            raise SafetyError("Unexpected outer ITIMER_REAL active before external homing")
        client_str = str(client_dir)
        inserted = False
        if client_str not in sys.path:
            sys.path.insert(0, client_str)
            inserted = True
        try:
            cached = sys.modules.get("startup_home")
            if cached is not None:
                cached_file = getattr(cached, "__file__", None)
                if not cached_file or Path(cached_file).resolve().parent != client_dir:
                    for mod_name in ("startup_home", "native_homing", "front_home", "home_geometry", "zero_servo", "feedback", "wire"):
                        mod = sys.modules.get(mod_name)
                        if mod is not None:
                            mf = getattr(mod, "__file__", None)
                            if not mf or Path(mf).resolve().parent != client_dir:
                                sys.modules.pop(mod_name, None)
            startup_home = importlib.import_module("startup_home")
            home_before_policy = startup_home.home_before_policy
        finally:
            if inserted and client_str in sys.path:
                sys.path.remove(client_str)

        robot = self._robot
        bridge = _HomingFeedbackBridge(self)
        sentinel = object()
        prev_monitor = getattr(robot, "_feedback_monitor", sentinel)
        prev_fault = getattr(robot, "_motor_fault_reason", sentinel)
        prev_emerg = getattr(robot, "_emergency_disable_requested", sentinel)
        robot._feedback_monitor = bridge
        robot._motor_fault_reason = None
        robot._emergency_disable_requested = False

        result: dict[str, Any] = {}

        def _event_cb(kind: str, **fields: Any) -> None:
            if kind in ("startup_home_started", "shutdown_home_started", "startup_home_complete", "shutdown_home_complete", "home_failed", "home_forward_plan"):
                logger.info("b601 external_home event=%s fields=%s", kind, fields)
            elif kind == "driver_home":
                logger.info("b601 driver_home [%s]: %s", fields.get("level"), fields.get("message"))

        added_runtime = False
        if client_str not in sys.path:
            sys.path.insert(0, client_str)
            added_runtime = True
        try:
            home_before_policy(
                robot,
                bridge,
                _event_cb,
                result,
                gripper_speed_deg_s=self.cfg.motion.gripper_speed_deg_s,
                phase=phase,
            )
            self.last_homing_result = result
            return result
        except BaseException:
            self.last_homing_result = result
            raise
        finally:
            if added_runtime and client_str in sys.path:
                sys.path.remove(client_str)
            if prev_monitor is sentinel:
                if hasattr(robot, "_feedback_monitor"):
                    delattr(robot, "_feedback_monitor")
            else:
                robot._feedback_monitor = prev_monitor
            if prev_fault is sentinel:
                if hasattr(robot, "_motor_fault_reason"):
                    delattr(robot, "_motor_fault_reason")
            else:
                robot._motor_fault_reason = prev_fault
            if prev_emerg is sentinel:
                if hasattr(robot, "_emergency_disable_requested"):
                    delattr(robot, "_emergency_disable_requested")
            else:
                robot._emergency_disable_requested = prev_emerg

    def _run_home_sequence(self, *, release_gripper: bool, phase: str) -> tuple[bool, bool]:
        """Release clamped gripper, then run configured external startup_home.py or native homing."""
        released = False
        with protect_shutdown_cleanup(
            reraise_keyboard_interrupt=(phase == "startup"),
            on_defer=lambda: logger.warning("Shutdown signal deferred during %s homing", phase),
        ):
            self._in_homing = True
            try:
                snap = self._poll_snapshot()
                cur = np.asarray(snap.physical_deg, dtype=np.float64)
                if snap.temperature_max_c >= self.cfg.thermal.auto_home_c:
                    logger.warning("b601 %s homing continuing with elevated peak_temp_c=%.1f temps=%s", phase, snap.temperature_max_c, snap.motor_temperature_c)

                if (
                    release_gripper
                    and self.cfg.shutdown.release_gripper_before_home
                    and cur[6] < self.cfg.shutdown.gripper_clamped_threshold_deg
                ):
                    with homing_deadline(15.0):
                        release_deg = opening_to_gripper_deg(self.cfg.shutdown.release_opening)
                        self._ramp_single_joint(cur, 6, release_deg, self.cfg.motion.gripper_speed_deg_s)
                        released = True
                        cur = np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)

                ext_dir = self.cfg.shutdown.homing_client_dir
                use_external = bool(ext_dir and (Path(ext_dir).expanduser() / "startup_home.py").is_file())
                if use_external:
                    self._run_external_homing_script(phase=phase)
                else:
                    with homing_deadline(self.cfg.shutdown.home_timeout_s):
                        retreat = self.kinematics.plan_front_retreat(
                            cur,
                            forward_limit_m=self.cfg.shutdown.front_home_limit_m,
                            clearance_m=self.cfg.shutdown.front_home_clearance_m,
                        )
                        for wp_arm in retreat:
                            wp = cur.copy()
                            wp[:6] = wp_arm
                            self._ramp_to(cur, wp, speed_deg_s=40.0, phase_label="front retreat")
                            cur = wp
                        if retreat:
                            cur = np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)

                        cur = self._home_arm_two_stage(cur)
                        if not self._is_arm_at_zero(cur):
                            raise SafetyError(
                                f"Arm did not reach zero before gripper refinement within {self.cfg.shutdown.homing_arm_tol_deg} deg: "
                                f"{[round(float(v), 2) for v in cur[:6]]}"
                            )
                        self._refine_gripper_zero()

                final_snap = self._poll_snapshot()
                if not self._is_arm_at_zero(final_snap.physical_deg):
                    raise SafetyError(
                        f"Arm did not reach zero within {self.cfg.shutdown.homing_arm_tol_deg} deg: "
                        f"{[round(v, 2) for v in final_snap.physical_deg[:6]]}"
                    )
                return True, released
            finally:
                self._in_homing = False

    def _check_homing_thermal(self, phase_label: str) -> None:
        snap = self._poll_snapshot()
        if snap.temperature_max_c >= self.cfg.thermal.auto_home_c:
            logger.warning("b601 continuing %s at peak_temp_c=%.1f (never disabling mid-air)", phase_label, snap.temperature_max_c)

    def _ramp_single_joint(self, start: np.ndarray, idx: int, target_val: float, speed_deg_s: float) -> None:
        dist = abs(target_val - start[idx])
        if dist < 1.0:
            return
        frames = max(1, math.ceil(dist / max(speed_deg_s, 1.0) * 30.0))
        for step in range(1, frames + 1):
            self._check_homing_thermal("gripper ramp")
            target = start.copy()
            target[idx] = start[idx] + (target_val - start[idx]) * (step / frames)
            self._send_physical(target)
            time.sleep(1.0 / 30.0)

    def _ramp_to(
        self,
        start: np.ndarray,
        target: np.ndarray,
        *,
        speed_deg_s: float = 40.0,
        phase_label: str = "homing",
    ) -> None:
        speeds = np.array([speed_deg_s] * 6 + [self.cfg.motion.gripper_speed_deg_s], dtype=np.float64)
        motion = CoordinatedTarget(start, target, speeds)
        dt = 1.0 / 30.0
        while True:
            self._check_homing_thermal(phase_label)
            cmd, done = motion.advance(dt)
            self._send_physical(cmd)
            if done:
                break
            time.sleep(dt)

    def _home_arm_two_stage(self, cur: np.ndarray) -> np.ndarray:
        """Native smooth 2-stage arm homing (Stage 1: 1/4/5/6->0, Stage 2: 2/3->0)."""
        stage1 = cur.copy()
        for idx in (0, 3, 4, 5):
            stage1[idx] = 0.0
        self._ramp_to(cur, stage1, speed_deg_s=25.0, phase_label="home_stage1")

        cur = np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)
        stage2 = cur.copy()
        stage2[:6] = 0.0
        self._ramp_to(cur, stage2, speed_deg_s=25.0, phase_label="home_stage2")

        dt = 1.0 / 30.0
        for _ in range(15):
            self._check_homing_thermal("home_settle")
            self._send_physical(stage2)
            time.sleep(dt)
        return np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)

    def _refine_gripper_zero(self) -> None:
        from ..safety import ZERO_MAX_REFINEMENT_S

        cur = np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)
        if not self._is_arm_at_zero(cur):
            raise SafetyError(
                f"Refusing gripper zero refinement while arm is off-zero: "
                f"{[round(float(v), 2) for v in cur[:6]]}"
            )
        self._ramp_single_joint(cur, 6, 0.0, self.cfg.motion.gripper_speed_deg_s)
        zero = np.zeros(7, dtype=np.float64)
        servo = ZeroGripperServo()
        self._zero_servo = servo
        max_steps = int(round(ZERO_MAX_REFINEMENT_S * 30.0))
        try:
            for _ in range(max_steps):
                self._send_physical(zero)
                time.sleep(1.0 / 30.0)
                snap = self._poll_snapshot()
                arrival = servo.observe(snap.physical_deg[6], time.monotonic(), ZERO_PRECISION_DEG)
                if arrival["stalled"]:
                    raise SafetyError(
                        f"Gripper zero stalled at {snap.physical_deg[6]:.3f}deg "
                        f"(target=0deg, no progress for {arrival['no_progress_s']:.2f}s)"
                    )
                if abs(snap.physical_deg[6]) <= ZERO_PRECISION_DEG and arrival["stationary"]:
                    return
            snap = self._poll_snapshot()
            if abs(snap.physical_deg[6]) > ZERO_PRECISION_DEG:
                raise SafetyError(
                    f"Gripper zero not reached within {ZERO_MAX_REFINEMENT_S:g}s: "
                    f"gripper={snap.physical_deg[6]:.3f}deg"
                )
        finally:
            self._zero_servo = None

    def enable(self) -> None:
        """Connect, zero-jump enable per motor, auto-home if needed, and start 30 Hz servo."""
        if self._enabled or self._ever_enabled:
            raise SafetyError("B601 hardware may only be enabled once per lifecycle")
        if self._robot is None:
            self.open_observation()
        clear_res = clear_disabled_startup_faults(self.cfg)
        self.cleared_startup_fault_motors = list(clear_res["cleared_motor_ids"])
        if self.cleared_startup_fault_motors:
            self.preflight_latched_faults = {}
        snap = self._poll_snapshot()
        self._last_snapshot = snap
        if not self.thermal.startup_allowed(snap.motor_temperature_c, snap.can_motor_temperature_c):
            raise SafetyError(f"Startup temperature >= {self.cfg.thermal.startup_max_c} C")
        self._ever_enabled = True
        self._enable_without_zero_gate()
        self._enabled = True
        self.enabled_at_monotonic = time.monotonic()

        try:
            snap = self._poll_snapshot()
            self._last_snapshot = snap
            arm_ok = all(abs(snap.physical_deg[i]) <= self.cfg.shutdown.startup_arm_zero_tol_deg for i in range(6))
            grip_ok = abs(snap.physical_deg[6]) <= self.cfg.shutdown.startup_gripper_zero_tol_deg
            if not (arm_ok and grip_ok):
                self._run_home_sequence(release_gripper=False, phase="startup")
                snap = self._poll_snapshot()
                self._last_snapshot = snap
            self._command_phys = np.asarray(snap.physical_deg, dtype=np.float64)
            self._stop_servo.clear()
            self._servo_thread = threading.Thread(target=self._servo_loop, name="b601-servo-owner", daemon=False)
            self._servo_thread.start()
        except BaseException:
            self.safe_shutdown("startup_failed", emergency=False)
            raise

    def _hold_until_stopped(self, hold_pose: np.ndarray | None, period: float) -> None:
        """Keep holding hold_pose at 30 Hz with zero gap until safe_shutdown stops the servo."""
        if hold_pose is None:
            self._stop_servo.wait()
            return
        next_warn = time.monotonic() + 5.0
        while not self._stop_servo.is_set():
            begin = time.monotonic()
            try:
                with self._lock:
                    self._send_physical(hold_pose)
            except BaseException as exc:
                now = time.monotonic()
                if now >= next_warn:
                    logger.error("b601 fault-hold send error: %s", exc)
                    next_warn = now + 5.0
            sleep_s = period - (time.monotonic() - begin)
            if sleep_s > 0.0:
                self._stop_servo.wait(sleep_s)

    def _servo_loop(self) -> None:
        period = 1.0 / self.cfg.motion.hz
        governor = TrackingGovernor(self.cfg.tracking, arm_speed_deg_s=self.cfg.motion.arm_speed_deg_s)
        next_temp_log = 0.0
        unexpected_disable_streak = 0
        fault_hold_pose: np.ndarray | None = None
        active: tuple[np.ndarray, threading.Event, dict] | None = None
        motion: CoordinatedTarget | None = None
        try:
            while not self._stop_servo.is_set():
                begin = time.monotonic()
                with self._lock:
                    snap = self._poll_snapshot()
                    self._last_snapshot = snap
                    if self._enabled and any(snap.modes.get(j) == 0 for j in JOINTS[:6]):
                        unexpected_disable_streak += 1
                        if unexpected_disable_streak >= 3:
                            self.fault_reason = "motor_unexpected_disable"
                            self.fault_diagnostics = {
                                "modes": dict(snap.modes),
                                "physical_deg": list(snap.physical_deg),
                                "motor_temperature_c": dict(snap.motor_temperature_c),
                                "consecutive_mode0": unexpected_disable_streak,
                            }
                            logger.error("b601 unexpected disable fault=%s diagnostics=%s", self.fault_reason, self.fault_diagnostics)
                            self.shutdown_requested.set()
                            if active is not None:
                                active[2].update(ok=False, error=self.fault_reason)
                                active[1].set()
                                active, motion = None, None
                            fault_hold_pose = (
                                self._command_phys.copy()
                                if self._command_phys is not None
                                else np.asarray(snap.physical_deg, dtype=np.float64)
                            )
                            break
                    else:
                        unexpected_disable_streak = 0

                    t_status = self.thermal.evaluate_debounced(snap.motor_temperature_c, snap.can_motor_temperature_c)
                    if t_status.glitch_readings or (t_status.raw_action != "ok" and t_status.action == "ok"):
                        logger.warning("b601 transient thermal reading (%d/%d): peak_joint=%s peak_c=%.1f glitch=%s temps=%s",
                            t_status.consecutive_over_limit, self.cfg.thermal.debounce_frames,
                            t_status.peak_joint, t_status.peak_c, t_status.glitch_readings, snap.motor_temperature_c)
                    if begin >= next_temp_log:
                        logger.info("b601 peak_temp_c=%.1f action=%s", t_status.peak_c, t_status.action)
                        next_temp_log = begin + 1.0
                    if t_status.action != "ok":
                        self.fault_reason = (
                            "thermal_sensor_fault"
                            if (t_status.glitch_readings and t_status.consecutive_over_limit >= self.cfg.thermal.debounce_frames and t_status.raw_action == "auto_home")
                            else f"thermal_{t_status.action}"
                        )
                        self.fault_diagnostics = {
                            "peak_c": t_status.peak_c, "peak_joint": t_status.peak_joint,
                            "consecutive_over_limit": t_status.consecutive_over_limit,
                            "motor_temperature_c": dict(snap.motor_temperature_c),
                            "glitch_readings": dict(t_status.glitch_readings),
                            "physical_deg": list(snap.physical_deg),
                            "auto_home_c": self.cfg.thermal.auto_home_c,
                            "hard_disable_c": self.cfg.thermal.hard_disable_c,
                        }
                        logger.error("b601 thermal trigger fault=%s diagnostics=%s", self.fault_reason, self.fault_diagnostics)
                        self.shutdown_requested.set()
                        if active is not None:
                            active[2].update(ok=False, error=self.fault_reason)
                            active[1].set()
                            active, motion = None, None
                        fault_hold_pose = (
                            self._command_phys.copy()
                            if self._command_phys is not None
                            else np.asarray(snap.physical_deg, dtype=np.float64)
                        )
                        break

                    previous = self._command_phys if self._command_phys is not None else np.asarray(snap.physical_deg)
                    measured = np.asarray(snap.physical_deg, dtype=np.float64)
                    governor.check_hold(previous, measured)
                    if active is None:
                        try:
                            active = self._pending.get_nowait()
                        except queue.Empty:
                            pass
                        if active is not None:
                            governor.start_sample()
                            motion = CoordinatedTarget(previous, active[0], self.speeds)
                    if active is not None and motion is not None:
                        cand, _ = motion.preview(period)
                        scale, _ = governor.limit(previous, cand, measured, period)
                        if scale <= 0.0:
                            applied, done = previous, False
                        else:
                            applied, done = motion.advance(period * scale)
                        self._send_physical(applied)
                        if done:
                            active[2].update(ok=True, measured_deg=tuple(float(v) for v in applied), min_scale=governor.minimum_scale)
                            active[1].set()
                            active, motion = None, None
                    else:
                        self._send_physical(previous)
                sleep_s = period - (time.monotonic() - begin)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        except BaseException as exc:
            self.fault_reason = getattr(exc, "reason", f"{type(exc).__name__}: {exc}")
            self.fault_diagnostics = {
                "exception_type": type(exc).__name__, "exception_message": str(exc),
                "last_peak_temp_c": None if self._last_snapshot is None else self._last_snapshot.temperature_max_c,
                "last_motor_temperature_c": {} if self._last_snapshot is None else dict(self._last_snapshot.motor_temperature_c),
            }
            logger.error("b601 servo fault=%s diagnostics=%s", self.fault_reason, self.fault_diagnostics)
            self.shutdown_requested.set()
            if active is not None:
                active[2].update(ok=False, error=self.fault_reason)
                active[1].set()
            if self._command_phys is not None:
                fault_hold_pose = self._command_phys.copy()
            elif self._last_snapshot is not None:
                fault_hold_pose = np.asarray(self._last_snapshot.physical_deg, dtype=np.float64)
        if self.shutdown_requested.is_set() and not self._stop_servo.is_set():
            self._hold_until_stopped(fault_hold_pose, period)

    def read_state(self) -> HardwareSnapshot:
        with self._lock:
            if self._robot is not None and not self.shutdown_complete.is_set():
                self._last_snapshot = self._poll_snapshot()
            if self._last_snapshot is None:
                raise SafetyError("No B601 state available")
            return self._last_snapshot

    def observe(self, cameras: Sequence[str] | None = None) -> tuple[HardwareSnapshot, dict[str, np.ndarray]]:
        snap = self.read_state()
        frames = self.cameras.capture(cameras)
        return snap, frames

    def execute_joint_trajectory(self, waypoints_physical_deg: Sequence[Sequence[float]]) -> MotionReceipt:
        if not self._enabled or self._servo_thread is None:
            return MotionReceipt(
                False, self.read_state().physical_deg, 0, 0.0,
                execution_outcome="none", stop_confirmed=True,
                requires_operator_recovery=True, reason="hardware_not_enabled",
            )
        total_ticks = 0
        started = time.monotonic()
        for wp in waypoints_physical_deg:
            arr = np.asarray(wp, dtype=np.float64)
            if arr.shape != (7,) or not np.isfinite(arr).all():
                return MotionReceipt(
                    False, self.read_state().physical_deg, total_ticks, time.monotonic() - started,
                    execution_outcome="partial" if total_ticks > 0 else "none",
                    stop_confirmed=True, reason="invalid_waypoint",
                )
            if np.any(arr < self.limits[:, 0]) or np.any(arr > self.limits[:, 1]):
                return MotionReceipt(
                    False, self.read_state().physical_deg, total_ticks, time.monotonic() - started,
                    execution_outcome="none" if total_ticks == 0 else "partial",
                    stop_confirmed=True, reason="joint_limits_exceeded",
                )
            done = threading.Event()
            result: dict[str, Any] = {}
            self._pending.put((arr, done, result), timeout=1.0)
            if not done.wait(timeout=self.cfg.tracking.max_wait_s + 20.0):
                return MotionReceipt(
                    False, self.read_state().physical_deg, total_ticks, time.monotonic() - started,
                    execution_outcome="unknown", stop_confirmed=False,
                    requires_operator_recovery=True, reason="servo_wait_timeout",
                )
            if not result.get("ok"):
                return MotionReceipt(
                    False, self.read_state().physical_deg, total_ticks, time.monotonic() - started,
                    execution_outcome="partial" if total_ticks > 0 else "none",
                    stop_confirmed=True, requires_operator_recovery=True,
                    reason="tracking_interrupted", diagnostics=result,
                )
            total_ticks += 1
        return MotionReceipt(
            True, self.read_state().physical_deg, total_ticks, time.monotonic() - started,
            stop_confirmed=True, diagnostics={"waypoints": len(waypoints_physical_deg)},
        )

    def hold(self, duration_s: float, *, gripper_deg: float | None = None) -> MotionReceipt:
        with self._lock:
            base = (
                self._command_phys.copy()
                if self._command_phys is not None
                else np.asarray(self.read_state().physical_deg, dtype=np.float64)
            )
        cur = base.copy()
        if gripper_deg is not None:
            cur[6] = float(gripper_deg)
        receipt = self.execute_joint_trajectory([cur])
        if not receipt.ok:
            return receipt
        remaining = max(0.0, float(duration_s) - receipt.duration_s)
        if remaining > 0.0:
            wait_started = time.monotonic()
            if self.shutdown_requested.wait(remaining):
                return MotionReceipt(
                    False,
                    self.read_state().physical_deg,
                    receipt.ticks,
                    receipt.duration_s + (time.monotonic() - wait_started),
                    execution_outcome="partial",
                    stop_confirmed=True,
                    requires_operator_recovery=True,
                    reason=str(self.fault_reason or "shutdown_requested"),
                )
        return MotionReceipt(
            True, self.read_state().physical_deg,
            receipt.ticks + int(round(remaining * self.cfg.motion.hz)),
            receipt.duration_s + remaining, stop_confirmed=True,
        )

    def _disable_and_verify_mode0(self) -> tuple[str, dict[str, int | None], list[str]]:
        robot = self._robot
        errors: list[str] = []
        verified_modes: dict[str, int | None] = {joint: None for joint in JOINTS}
        if robot is None or getattr(robot, "bus", None) is None:
            return "not_required", verified_modes, errors
        bus = robot.bus
        motors = robot.motors
        for joint in reversed(JOINTS):
            motor = motors.get(joint)
            if motor is None:
                continue
            for attempt in range(self.cfg.shutdown.disable_retries):
                try:
                    motor.disable()
                    break
                except Exception as exc:
                    if attempt + 1 == self.cfg.shutdown.disable_retries:
                        errors.append(f"{joint}.disable(): {exc}")
                    time.sleep(0.02)
        try:
            bus.disable_all()
        except Exception as exc:
            errors.append(f"bus.disable_all(): {exc}")

        for _ in range(3):
            for motor in motors.values():
                try:
                    _request_motor_feedback(motor)
                except Exception:
                    pass
            time.sleep(0.01)
            try:
                bus.poll_feedback_once()
            except Exception:
                pass
            all_zero = True
            for joint in JOINTS:
                mode = _extract_robstride_mode(motors[joint].get_state()) if joint in motors else None
                verified_modes[joint] = mode
                if mode != 0:
                    all_zero = False
            if all_zero:
                return "verified_mode0", verified_modes, errors
            time.sleep(0.05)

        errors.append(f"Unverified mode=0 feedback: {verified_modes}")
        return "failed", verified_modes, errors

    def _is_arm_at_zero(self, phys_deg: Sequence[float] | None = None) -> bool:
        if phys_deg is None:
            try:
                phys_deg = self._poll_snapshot().physical_deg
            except Exception:
                return False
        return all(abs(float(phys_deg[i])) <= self.cfg.shutdown.homing_arm_tol_deg for i in range(6))

    def _wait_operator_confirm_hold(self, reason: str, hold_deg: np.ndarray | None) -> None:
        """Keep motors energized holding current pose until operator supports arm and presses Ctrl+C."""
        confirmed = threading.Event()
        prev_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            prev_handlers = {
                sig: signal.signal(sig, lambda *_args: confirmed.set())
                for sig in (signal.SIGINT, signal.SIGTERM)
            }
        pose_label = [round(float(v), 2) for v in hold_deg[:6]] if hold_deg is not None else "unavailable"
        msg = (
            f"SAFETY HOLD ({reason}): B601 arm is NOT at zero (arm_deg={pose_label}). "
            "Motors stay ENABLED holding current pose. Physically support the arm by hand, then press Ctrl+C to disable motors."
        )
        logger.error(msg)
        print(msg, file=sys.stderr, flush=True)
        next_warn = time.monotonic() + 5.0
        try:
            while not confirmed.is_set():
                if hold_deg is not None:
                    try:
                        self._send_physical(hold_deg)
                    except BaseException as exc:
                        now = time.monotonic()
                        if now >= next_warn:
                            logger.error("SAFETY HOLD send error: %s", exc)
                            next_warn = now + 5.0
                confirmed.wait(1.0 / 30.0)
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)

    def safe_shutdown(self, reason: str, *, emergency: bool = False) -> ShutdownReport:
        """Idempotent main-thread shutdown: always home first; never auto-disable off-zero."""
        started = time.monotonic()
        if self.shutdown_complete.is_set() and self.shutdown_report is not None:
            return self.shutdown_report

        self._stop_servo.set()
        if self._servo_thread is not None and self._servo_thread is not threading.current_thread():
            self._servo_thread.join(timeout=2.0)

        homing_status = "not_required"
        released = False
        errors: list[str] = []
        disable_status = "not_required"
        verified_modes: dict[str, int | None] = {joint: None for joint in JOINTS}
        at_zero = True
        hold_deg: np.ndarray | None = None
        if self._command_phys is not None:
            hold_deg = self._command_phys.copy()
        elif self._last_snapshot is not None:
            hold_deg = np.asarray(self._last_snapshot.physical_deg, dtype=np.float64)

        with protect_shutdown_cleanup(on_defer=lambda: logger.warning("Signal deferred during safe shutdown")):
            if self._enabled and not emergency:
                try:
                    _, released = self._run_home_sequence(release_gripper=True, phase="shutdown")
                    if self._is_arm_at_zero():
                        homing_status = "completed"
                        at_zero = True
                    else:
                        homing_status = "failed"
                        at_zero = False
                        errors.append("homing: arm still outside zero tolerance after homing")
                except (HomingTimeout, KeyboardInterrupt, Exception) as exc:
                    homing_status = "failed"
                    at_zero = self._is_arm_at_zero()
                    errors.append(f"homing: {type(exc).__name__}: {exc}")
            elif self._enabled:
                homing_status = "skipped_emergency"
                at_zero = self._is_arm_at_zero()
            if self._enabled and not at_zero:
                try:
                    hold_deg = np.asarray(self._poll_snapshot().physical_deg, dtype=np.float64)
                except Exception:
                    pass

        if self._enabled and not at_zero:
            self._wait_operator_confirm_hold(reason, hold_deg)

        with protect_shutdown_cleanup(on_defer=lambda: logger.warning("Signal deferred during final disable")):
            try:
                if self._enabled or self._ever_enabled:
                    disable_status, verified_modes, d_errors = self._disable_and_verify_mode0()
                    errors.extend(d_errors)
                self._enabled = False
            finally:
                errors.extend(self._close_robot_handles())
                self.cameras.close()
                if self._lock_stack is not None:
                    self._lock_stack.close()
                    self._lock_stack = None

        report = ShutdownReport(
            reason=reason,
            homing=homing_status,  # type: ignore[arg-type]
            gripper_released=released,
            disable=disable_status,  # type: ignore[arg-type]
            verified_modes=verified_modes,
            errors=tuple(errors),
            elapsed_s=round(time.monotonic() - started, 4),
        )
        self.shutdown_report = report
        self.shutdown_complete.set()
        return report

    def close(self) -> None:
        self.safe_shutdown("close")
