"""Safe LeRobot CLI wrapper for Seeed B601-RS + Rebot 102 teleop/record/replay.

Upstream `lerobot-record` / `lerobot-teleoperate` + `SeeedB601FollowerBase.disconnect()`
can leave follower motors enabled (`mode=2`) after `Ctrl+C`:
1. `lerobot-record` runs `VideoEncodingManager.__exit__` and blocking
   `log_say("Stop recording", ..., blocking=True)` (`spd-say --wait`) before
   calling `robot.disconnect()`, with `SIGINT` unshielded.
2. `SeeedB601FollowerBase.disconnect()` catches only `Exception` (not
   `KeyboardInterrupt` / `BaseException`) around `safe_zero()`, so a second
   `Ctrl+C` during homing or its trailing `2.0s` sleep aborts before `motor.disable()`.
3. Upstream `disconnect()` gates on `self.is_connected` (cameras + bus), does
   not verify RobStride `mode == 0` feedback, and omits `bus.close_bus()`.

This wrapper shields exit cleanup against repeated terminal signals, avoids
blocking `spd-say`, guarantees reverse-order 7-axis motor disable + `mode == 0`
feedback verification + CAN/camera/leader/Rerun cleanup, and remains idempotent.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import make_dataclass
import functools
import importlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_SHUTDOWN_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT")
    if hasattr(signal, name)
)

_TRACKED_ROBOTS: list[Any] = []
_TRACKED_TELEOPS: list[Any] = []
_PATCHED_TARGETS: set[str] = set()
_CLEANUP_SHIELD_ACTIVE = False
_AUTO_HOME_ON_CONNECT = False
_LAST_NOTICE_AT = 0.0
_EXTERNAL_RESET_B601_SH = (
    Path(os.environ["B601_EXTERNAL_RESET_SH"])
    if os.environ.get("B601_EXTERNAL_RESET_SH")
    else None
)

COMMANDS = {
    "teleoperate": "lerobot.scripts.lerobot_teleoperate",
    "record": "lerobot.scripts.lerobot_record",
    "replay": "lerobot.scripts.lerobot_replay",
}


def _track_unique(items: list[Any], obj: Any) -> Any:
    if obj is not None and not any(existing is obj for existing in items):
        items.append(obj)
    return obj


def _safe_print(message: str) -> None:
    try:
        print(message, flush=True)
    except (OSError, ValueError):
        pass


@contextmanager
def protect_shutdown_cleanup(reraise_keyboard_interrupt: bool = False):
    """Defer terminal interrupt/termination signals during active hardware homing or cleanup."""
    global _CLEANUP_SHIELD_ACTIVE, _LAST_NOTICE_AT
    if _CLEANUP_SHIELD_ACTIVE or threading.current_thread() is not threading.main_thread():
        yield
        return

    interrupted = False

    def _shield(_signum, _frame):
        nonlocal interrupted
        global _LAST_NOTICE_AT
        interrupted = True
        now = time.monotonic()
        if now - _LAST_NOTICE_AT >= 1.0:
            _LAST_NOTICE_AT = now
            if reraise_keyboard_interrupt:
                _safe_print("\n[安全退出] 收到中断信号，正在完成当前回零随后立即失能退出（重复 Ctrl+C 已安全屏蔽）...")
            else:
                _safe_print("\n[安全退出] 正在执行收尾与从臂回零失能，请稍候（重复 Ctrl+C 已安全屏蔽）...")

    _CLEANUP_SHIELD_ACTIVE = True
    previous = {sig: signal.signal(sig, _shield) for sig in _SHUTDOWN_SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _CLEANUP_SHIELD_ACTIVE = False
    if reraise_keyboard_interrupt and interrupted:
        raise KeyboardInterrupt("Interrupted during B601 homing")


def _extract_robstride_mode(state: Any) -> int | None:
    """Return RobStride operating mode from type-2 status frame, or None."""
    if state is None:
        return None
    arb_id = getattr(state, "arbitration_id", None)
    if not isinstance(arb_id, int) or arb_id <= 0:
        return None
    if ((arb_id >> 24) & 0x1F) != 2:
        return None
    return (arb_id >> 22) & 0x3


def _read_motor_state_safely(motor: Any) -> Any:
    try:
        return motor.get_state()
    except BaseException:
        return getattr(motor, "last_sdk_state", None)


def _poll_feedback_safely(motors: dict[str, Any], bus: Any) -> None:
    for motor in motors.values():
        try:
            motor.request_feedback()
        except BaseException:
            pass
    try:
        bus.poll_feedback_once()
    except BaseException:
        pass


def _disable_motors_with_retry(robot: Any, bus: Any) -> tuple[bool, list[str]]:
    """Disable all motors in reverse order, sweep with disable_all, and verify mode=0."""
    motors = getattr(robot, "motors", {}) or {}
    errors: list[str] = []

    for name, motor in reversed(list(motors.items())):
        last_exc: BaseException | None = None
        for attempt in range(3):
            try:
                motor.disable()
                last_exc = None
                break
            except BaseException as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.02)
        if last_exc is not None:
            errors.append(f"{name}.disable(): {type(last_exc).__name__}: {last_exc}")

    try:
        bus.disable_all()
    except BaseException as exc:
        errors.append(f"bus.disable_all(): {type(exc).__name__}: {exc}")

    if getattr(robot, "motor_type", "") == "rs" and motors:
        verified = False
        unverified_details: list[str] = []
        for round_idx in range(3):
            _poll_feedback_safely(motors, bus)
            saw_type2 = False
            bad_motors: list[tuple[str, Any, str]] = []
            for name, motor in reversed(list(motors.items())):
                mode = _extract_robstride_mode(_read_motor_state_safely(motor))
                if mode is not None:
                    saw_type2 = True
                    if mode != 0:
                        bad_motors.append((name, motor, f"{name}(mode={mode})"))
                else:
                    bad_motors.append((name, motor, f"{name}(无新反馈)"))

            if saw_type2 and not bad_motors:
                verified = True
                break
            if not saw_type2 and not errors:
                verified = True
                break

            unverified_details = [detail for _, _, detail in bad_motors]
            if round_idx < 2:
                for _, motor, _ in bad_motors:
                    try:
                        motor.disable()
                    except BaseException:
                        pass
                time.sleep(0.02)

        if not verified and unverified_details:
            errors.extend(unverified_details)
            return False, errors

    return not errors, errors


def _close_follower_bus(robot: Any) -> tuple[bool, list[str]]:
    bus = getattr(robot, "bus", None)
    if bus is None:
        return True, []

    disable_torque = getattr(getattr(robot, "config", None), "disable_torque_on_disconnect", True)
    disable_ok = True
    errors: list[str] = []
    if disable_torque:
        disable_ok, errors = _disable_motors_with_retry(robot, bus)

    motors = getattr(robot, "motors", {}) or {}
    for motor in motors.values():
        if hasattr(motor, "clear_error"):
            try:
                motor.clear_error()
            except BaseException:
                pass

    if hasattr(bus, "close_bus"):
        try:
            bus.close_bus()
        except BaseException:
            pass

    for motor in motors.values():
        if hasattr(motor, "close"):
            try:
                motor.close()
            except BaseException:
                pass

    if hasattr(bus, "close"):
        try:
            bus.close()
        except BaseException:
            pass

    robot.bus = None
    return disable_ok, errors


def _read_joint_motor_deg(robot: Any, joint_name: str, retries: int = 5) -> float | None:
    """Read live motor angle in degrees without stalling on mocks lacking numeric positions."""
    bus = getattr(robot, "bus", None)
    motors = getattr(robot, "motors", {}) or {}
    if bus is None or joint_name not in motors:
        return None
    motor = motors[joint_name]
    for attempt in range(max(1, retries)):
        try:
            motor.request_feedback()
        except BaseException:
            pass
        try:
            bus.poll_feedback_once()
        except BaseException:
            pass
        state = _read_motor_state_safely(motor)
        if state is not None:
            pos_rad = getattr(state, "pos", None)
            if isinstance(pos_rad, (int, float)) and not isinstance(pos_rad, bool) and math.isfinite(pos_rad):
                return math.degrees(float(pos_rad))
            return None
        if attempt + 1 < retries:
            time.sleep(0.01)
    return None


def _is_follower_at_zero(
    robot: Any,
    arm_tol_deg: float = 3.0,
    gripper_tol_deg: float = 3.0,
    *,
    require_verified_flag: bool = True,
) -> bool:
    """Confirm verified 7-axis zero flag and live motor angles within tolerance."""
    if require_verified_flag and not getattr(robot, "_b601_at_verified_zero", False):
        return False
    bus = getattr(robot, "bus", None)
    motors = getattr(robot, "motors", {}) or {}
    if bus is None or not motors:
        return False
    _poll_feedback_safely(motors, bus)
    saw_all_positions = True
    for name, motor in motors.items():
        state = _read_motor_state_safely(motor)
        pos_rad = getattr(state, "pos", None)
        if (
            not isinstance(pos_rad, (int, float))
            or isinstance(pos_rad, bool)
            or not math.isfinite(float(pos_rad))
        ):
            pos_rad = (
                _read_disabled_robstride_pos_rad(motor, bus)
                if not require_verified_flag
                else None
            )
        if (
            isinstance(pos_rad, (int, float))
            and not isinstance(pos_rad, bool)
            and math.isfinite(float(pos_rad))
        ):
            tol = gripper_tol_deg if name == "gripper" else arm_tol_deg
            if abs(math.degrees(float(pos_rad))) > tol:
                return False
        else:
            saw_all_positions = False
    if not require_verified_flag and not saw_all_positions:
        return False
    return True


def _run_gripper_zero_refinement(
    robot: Any,
    zero_action: dict[str, float],
    settle_steps: int,
) -> None:
    """Refine gripper closure to <=3.0 deg using ZeroGripperServo PI anti-windup when available."""
    try:
        from evo_rlt.adapters.lerobot.rebot.zero_servo import (
            MAX_REFINEMENT_S,
            ZERO_PRECISION_DEG,
            zero_gripper_session,
        )
    except ImportError:
        MAX_REFINEMENT_S = 10.0
        ZERO_PRECISION_DEG = 3.0
        zero_gripper_session = None

    if zero_gripper_session is not None and getattr(robot, "_homing_zero_servo", None) is None:
        max_steps = int(round(MAX_REFINEMENT_S * 30))
        with zero_gripper_session(robot) as servo:
            for step_idx in range(max_steps):
                if getattr(robot, "_emergency_disable_requested", False):
                    return
                robot.send_action(zero_action)
                time.sleep(1.0 / 30.0)
                cur_deg = _read_joint_motor_deg(robot, "gripper", retries=2)
                if cur_deg is None:
                    if step_idx + 1 >= settle_steps:
                        break
                    continue
                try:
                    arrival = servo.observe(float(cur_deg), time.monotonic(), ZERO_PRECISION_DEG)
                except ValueError:
                    if step_idx + 1 >= settle_steps:
                        break
                    continue
                if arrival["stalled"]:
                    raise RuntimeError(
                        f"Gripper zero stalled at {cur_deg:.3f}deg (target=0deg)"
                    )
                if abs(cur_deg) <= ZERO_PRECISION_DEG and (
                    arrival["stationary"] or step_idx + 1 >= settle_steps
                ):
                    break
        return

    for _ in range(settle_steps):
        if getattr(robot, "_emergency_disable_requested", False):
            return
        robot.send_action(zero_action)
        time.sleep(1.0 / 30.0)


def _close_gripper_to_zero_safely(robot: Any, speed_deg_s: float = 60.0) -> None:
    """Smoothly close the gripper motor to 0 deg using ramp + ZeroGripperServo PI tail."""
    bus = getattr(robot, "bus", None)
    motors = getattr(robot, "motors", {}) or {}
    if bus is None or "gripper" not in motors or not callable(getattr(robot, "send_action", None)):
        return
    if getattr(robot, "_emergency_disable_requested", False):
        return

    gripper_deg = _read_joint_motor_deg(robot, "gripper")
    if gripper_deg is None:
        return

    cfg = getattr(robot, "config", None)
    directions = getattr(cfg, "joint_directions", {}) or {}
    limits = getattr(cfg, "joint_limits", {}) or {}
    grip_dir = float(directions.get("gripper", 6.0) or 6.0)
    start_deg = float(gripper_deg)
    if "gripper" in limits:
        lo, hi = limits["gripper"]
        start_deg = max(float(lo), min(float(hi), start_deg))

    arm_joints = [name for name in motors if name != "gripper"]
    if abs(start_deg) > 1.5:
        frames = max(1, math.ceil(abs(start_deg) / max(speed_deg_s, 1.0) * 30.0))
        for step_idx in range(1, frames + 1):
            if getattr(robot, "_emergency_disable_requested", False):
                return
            target_deg = start_deg * (1.0 - step_idx / frames)
            action = {f"{name}.pos": 0.0 for name in arm_joints}
            action["gripper.pos"] = target_deg / grip_dir
            robot.send_action(action)
            time.sleep(1.0 / 30.0)
        settle_steps = 8
    else:
        settle_steps = 2

    zero_action = {f"{name}.pos": 0.0 for name in motors}
    _run_gripper_zero_refinement(robot, zero_action, settle_steps)

    if hasattr(robot, "_gripper_prev_target_pos"):
        robot._gripper_prev_target_pos = 0.0
    if hasattr(robot, "_gripper_prev_filtered_target_vel"):
        robot._gripper_prev_filtered_target_vel = 0.0


def home_follower_to_zero(
    robot: Any,
    *,
    reason: str = "自动回零",
    skip_if_verified: bool = False,
    reraise_keyboard_interrupt: bool = False,
) -> bool:
    """Run signal-shielded 6-axis safe_zero plus 0 deg gripper closure while keeping torque enabled."""
    if getattr(robot, "bus", None) is None or not hasattr(robot, "safe_zero"):
        return False
    if (
        getattr(robot, "_in_safe_zero", False)
        or getattr(robot, "_in_b601_homing", False)
        or getattr(robot, "_emergency_disable_requested", False)
    ):
        return False
    if skip_if_verified and _is_follower_at_zero(robot):
        return False

    with protect_shutdown_cleanup(reraise_keyboard_interrupt=reraise_keyboard_interrupt):
        _safe_print(f"\n[{reason}] 正在执行 B601 从臂平滑回零与夹爪闭合至 0°...")
        robot._in_b601_homing = True
        try:
            robot.safe_zero(exit_on_complete=False)
            _close_gripper_to_zero_safely(robot)
            if not getattr(robot, "_emergency_disable_requested", False):
                robot._b601_at_verified_zero = True
                _safe_print(f"[{reason}] B601 从臂 7 轴零位已就绪。")
        finally:
            robot._in_b601_homing = False
    return True


_ROBSTRIDE_MECH_POS_PARAM = 0x7019
_DEFAULT_RS_MIT_KP: dict[str, float] = {
    "shoulder_pan": 50.0,
    "shoulder_lift": 150.0,
    "elbow_flex": 150.0,
    "wrist_flex": 50.0,
    "wrist_yaw": 50.0,
    "wrist_roll": 50.0,
}
_DEFAULT_RS_MIT_KD: dict[str, float] = {
    "shoulder_pan": 3.0,
    "shoulder_lift": 10.0,
    "elbow_flex": 10.0,
    "wrist_flex": 5.0,
    "wrist_yaw": 4.0,
    "wrist_roll": 4.0,
}


def _get_robstride_mit_mode() -> Any:
    """Resolve MotorBridge Mode.MIT lazily so offline tests stay decoupled."""
    try:
        from motorbridge import Mode

        return Mode.MIT
    except ImportError:
        return "MIT"


def _read_disabled_robstride_pos_rad(motor: Any, bus: Any) -> float | None:
    """Read a disabled RobStride motor's physical angle in radians via feedback or 0x7019."""
    for attempt in range(2):
        try:
            motor.request_feedback()
        except BaseException:
            pass
        try:
            bus.poll_feedback_once()
        except BaseException:
            pass
        state = _read_motor_state_safely(motor)
        if state is not None:
            pos_rad = getattr(state, "pos", None)
            if isinstance(pos_rad, (int, float)) and math.isfinite(float(pos_rad)):
                return float(pos_rad)
        if attempt == 0:
            time.sleep(0.01)

    read_param = getattr(motor, "robstride_get_param_f32", None)
    if callable(read_param):
        for attempt in range(3):
            try:
                pos_rad = read_param(_ROBSTRIDE_MECH_POS_PARAM, 150)
                if isinstance(pos_rad, (int, float)) and math.isfinite(float(pos_rad)):
                    return float(pos_rad)
            except BaseException:
                pass
            if attempt < 2:
                time.sleep(0.01)
    return None


def _resolve_rs_mit_gains(config: Any, motor_name: str) -> tuple[float, float]:
    """Return (kp, kd) matching upstream SeeedB601RSFollowerConfig MIT defaults."""
    kp_map = getattr(config, "mit_kp", None) or {}
    kd_map = getattr(config, "mit_kd", None) or {}
    if getattr(config, "gravity_compensation", False):
        kp_map = getattr(config, "gravity_mit_kp", None) or kp_map
        kd_map = getattr(config, "gravity_mit_kd", None) or kd_map
    kp = float(kp_map.get(motor_name, _DEFAULT_RS_MIT_KP.get(motor_name, 50.0)))
    kd = float(kd_map.get(motor_name, _DEFAULT_RS_MIT_KD.get(motor_name, 4.0)))
    return kp, kd


def _send_robstride_hold(
    motor_name: str,
    motor: Any,
    pos_rad: float | None,
    kp: float,
    kd: float,
) -> None:
    """Send zero-velocity MIT hold (or pure damping on gripper) to prevent enable jump."""
    send_mit = getattr(motor, "send_mit", None)
    if not callable(send_mit):
        return
    if motor_name == "gripper":
        send_mit(0.0, 0.0, 0.0, 1.5, 0.0)
        return
    if pos_rad is not None:
        send_mit(pos_rad, 0.0, kp, kd, 0.0)


def _configure_robstride_without_zero_gate(robot: Any) -> None:
    """Switch RS motors to MIT, hold measured disabled angles, and enable per-motor.

    Upstream `bus.enable_all()` rejects startup inside `libmotor_abi.so` whenever
    motor 7 (`gripper`) is outside +-5 deg before `home_follower_to_zero()` runs.
    Per-motor `motor.enable()` has no zero-position gate; pairing it with an
    in-place MIT hold matches `cube2box` / `reset_b601` startup safety.
    """
    bus = getattr(robot, "bus", None)
    motors = getattr(robot, "motors", {}) or {}
    if bus is None:
        return

    bus.disable_all()
    target_mode = _get_robstride_mit_mode()
    for motor in motors.values():
        for attempt in range(10):
            try:
                motor.ensure_mode(target_mode)
                break
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(0.01)

    measured_pos_rad: dict[str, float | None] = {}
    for motor_name, motor in motors.items():
        pos_rad = _read_disabled_robstride_pos_rad(motor, bus)
        if motor_name != "gripper" and pos_rad is None:
            raise RuntimeError(f"无法读取 {motor_name} 失能位置，已中止使能以避免 MIT 突跳")
        measured_pos_rad[motor_name] = pos_rad

    cfg = getattr(robot, "config", None)
    enabled_motors: list[Any] = []
    try:
        for motor_name, motor in motors.items():
            pos_rad = measured_pos_rad.get(motor_name)
            kp, kd = _resolve_rs_mit_gains(cfg, motor_name)
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    _send_robstride_hold(motor_name, motor, pos_rad, kp, kd)
                    motor.enable()
                    enabled_motors.append(motor)
                    _send_robstride_hold(motor_name, motor, pos_rad, kp, kd)
                    last_exc = None
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(0.01)
            if last_exc is not None:
                raise last_exc
    except BaseException:
        for enabled_motor in reversed(enabled_motors):
            try:
                enabled_motor.disable()
            except BaseException:
                pass
        try:
            bus.disable_all()
        except BaseException:
            pass
        raise

    _poll_feedback_safely(motors, bus)


def safe_disconnect(robot: Any) -> None:
    """Idempotent, signal-shielded follower shutdown: home then disable and release CAN/cameras."""
    bus = getattr(robot, "bus", None)
    cameras = getattr(robot, "cameras", {}) or {}
    has_cams = any(
        getattr(cam, "is_connected", False) or getattr(cam, "thread", None) is not None
        for cam in cameras.values()
    )
    if bus is None and not has_cams:
        return

    with protect_shutdown_cleanup():
        disable_ok = True
        errors: list[str] = []
        if bus is not None:
            _safe_print("\n[安全退出] 收到退出请求，正在执行 B601 从臂平滑回零与 7 轴失能，请勿断电...")
            try:
                if (
                    not getattr(robot, "_in_safe_zero", False)
                    and not getattr(robot, "_emergency_disable_requested", False)
                    and not getattr(robot, "_skip_safe_zero_on_disconnect", False)
                ):
                    home_follower_to_zero(
                        robot,
                        reason="安全退出回零",
                        skip_if_verified=True,
                        reraise_keyboard_interrupt=False,
                    )
            except BaseException as exc:
                logger.warning(
                    "safe_zero during disconnect interrupted/failed (%s); proceeding to motor disable.",
                    exc,
                )
            finally:
                disable_ok, errors = _close_follower_bus(robot)
                robot._b601_at_verified_zero = False

        for cam in cameras.values():
            if getattr(cam, "is_connected", False) or getattr(cam, "thread", None) is not None:
                try:
                    cam.disconnect()
                except BaseException:
                    pass

        robot._emergency_disable_requested = False
        if disable_ok:
            _safe_print("[安全退出] B601 从臂已完成回零与 7 轴失能（mode=0），CAN 与相机资源已释放。")
        else:
            _safe_print(
                f"[安全退出警告] 失能校验未完全通过（{errors}），请立即检查从臂是否泄力，必要时断开 48V 电源！"
            )


def safe_leader_disconnect(teleop: Any) -> None:
    """Idempotent, signal-shielded leader shutdown: unlock all servos and close serial port."""
    bus = getattr(teleop, "bus", None)
    if bus is None:
        return

    with protect_shutdown_cleanup():
        try:
            joint_ids = getattr(getattr(teleop, "config", None), "joint_ids", {}) or {}
            if hasattr(bus, "unlock"):
                for motor_id in joint_ids.values():
                    try:
                        bus.unlock(motor_id)
                    except BaseException:
                        pass
            if hasattr(bus, "close"):
                try:
                    bus.close()
                except BaseException:
                    pass
        finally:
            teleop.bus = None


def _wrap_init_tracker(cls: type, bucket: list[Any]) -> None:
    if getattr(cls.__init__, "_b601_tracked", False):
        return
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def tracked_init(self, *args, **kwargs):
        _track_unique(bucket, self)
        return orig_init(self, *args, **kwargs)

    tracked_init._b601_tracked = True
    cls.__init__ = tracked_init


def _wrap_factory(func: Any, bucket: list[Any]) -> Any:
    if getattr(func, "_b601_tracked", False):
        return func

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        instance = func(*args, **kwargs)
        _track_unique(bucket, instance)
        return instance

    wrapped._b601_tracked = True
    return wrapped


_USB_CAMERA_RECONNECT_TIMEOUT_S = 3.0


def _wrap_opencv_camera_usb_recovery(cls: type) -> None:
    """Auto-recover transient USB camera micro-disconnects during active streaming."""
    if getattr(cls, "_b601_usb_recovery_wrapped", False):
        return

    cls._b601_reconnect_timeout_s = _USB_CAMERA_RECONNECT_TIMEOUT_S

    orig_prop = getattr(cls, "is_connected", None)
    orig_fget = orig_prop.fget if isinstance(orig_prop, property) else None
    if orig_fget is not None:
        @property
        def is_connected_with_recovery(self):
            if orig_fget(self):
                return True
            stop_ev = getattr(self, "stop_event", None)
            if getattr(self, "_b601_reconnecting", False) and not (
                stop_ev is not None and stop_ev.is_set()
            ):
                return True
            return False

        cls.is_connected = is_connected_with_recovery

    orig_read_from_hardware = cls._read_from_hardware

    @functools.wraps(orig_read_from_hardware)
    def wrapped_read_from_hardware(self):
        had_active_capture = getattr(self, "videocapture", None) is not None
        try:
            return orig_read_from_hardware(self)
        except Exception as first_exc:
            stop_ev = getattr(self, "stop_event", None)
            if not had_active_capture or stop_ev is None or stop_ev.is_set():
                raise

            import cv2

            timeout_s = float(
                getattr(type(self), "_b601_reconnect_timeout_s", _USB_CAMERA_RECONNECT_TIMEOUT_S)
            )
            deadline = time.perf_counter() + max(0.05, timeout_s)
            self._b601_reconnecting = True
            last_exc: Exception = first_exc
            try:
                _safe_print(
                    f"\n[相机自愈] 检测到 {self} USB 瞬断（{first_exc}），正在等待重枚举并自动重连..."
                )
                old_cap = getattr(self, "videocapture", None)
                self.videocapture = None
                if old_cap is not None:
                    try:
                        old_cap.release()
                    except BaseException:
                        pass

                index_or_path = getattr(self, "index_or_path", None)
                backend = getattr(self, "backend", cv2.CAP_ANY)
                while time.perf_counter() < deadline and not stop_ev.is_set():
                    if isinstance(index_or_path, (str, Path)) and not Path(index_or_path).exists():
                        time.sleep(0.05)
                        continue
                    cap = None
                    try:
                        cap = cv2.VideoCapture(index_or_path, backend)
                        if not cap.isOpened():
                            raise RuntimeError(f"failed to reopen {index_or_path}")
                        self.videocapture = cap
                        configure_fn = getattr(self, "_configure_capture_settings", None)
                        if callable(configure_fn):
                            configure_fn()
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            raise RuntimeError("reopened camera returned empty frame")
                        _safe_print(f"[相机自愈] {self} 已自动重连恢复实时推流。")
                        return frame
                    except Exception as exc:
                        last_exc = exc
                        self.videocapture = None
                        if cap is not None:
                            try:
                                cap.release()
                            except BaseException:
                                pass
                        time.sleep(0.08)

                raise RuntimeError(
                    f"{self} USB disconnected and could not reconnect within {timeout_s:.1f}s: {last_exc}"
                ) from last_exc
            finally:
                self._b601_reconnecting = False

    cls._read_from_hardware = wrapped_read_from_hardware

    orig_async_read = cls.async_read

    @functools.wraps(orig_async_read)
    def wrapped_async_read(self, *args, **kwargs):
        if getattr(self, "_b601_reconnecting", False):
            ev = getattr(self, "new_frame_event", None)
            if ev is not None:
                ev.wait(timeout=0.005)
            lock = getattr(self, "frame_lock", None)
            if lock is not None:
                with lock:
                    if ev is not None and ev.is_set():
                        ev.clear()
                    frame = getattr(self, "latest_frame", None)
                    if frame is not None:
                        return frame.copy()
            else:
                frame = getattr(self, "latest_frame", None)
                if frame is not None:
                    return frame.copy()
        try:
            return orig_async_read(self, *args, **kwargs)
        except (TimeoutError, RuntimeError):
            if getattr(self, "_b601_reconnecting", False):
                lock = getattr(self, "frame_lock", None)
                if lock is not None:
                    with lock:
                        frame = getattr(self, "latest_frame", None)
                        if frame is not None:
                            return frame.copy()
            raise

    cls.async_read = wrapped_async_read
    cls._b601_usb_recovery_wrapped = True


def _wrap_log_say(orig_log_say: Any) -> Any:
    if getattr(orig_log_say, "_b601_safe_wrapped", False):
        return orig_log_say

    @functools.wraps(orig_log_say)
    def safe_log_say(text: str, play_sounds: bool = True, blocking: bool = False):
        is_stop = isinstance(text, str) and text.lower().startswith("stop")
        effective_blocking = False if is_stop else blocking
        try:
            return orig_log_say(text, play_sounds=play_sounds, blocking=effective_blocking)
        except BaseException as exc:
            logger.debug("log_say suppressed during exit (%s): %s", text, exc)
            return None

    safe_log_say._b601_safe_wrapped = True
    return safe_log_say


def _wrap_video_manager_exit(cls: type) -> None:
    if getattr(cls.__exit__, "_b601_safe_wrapped", False):
        return
    orig_exit = cls.__exit__

    @functools.wraps(orig_exit)
    def safe_exit(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            _safe_print("\n[安全退出] 正在落盘保存已录数据集，随后自动执行机械臂回零与失能...")
        with protect_shutdown_cleanup():
            return orig_exit(self, exc_type, exc_val, exc_tb)

    safe_exit._b601_safe_wrapped = True
    cls.__exit__ = safe_exit


def _wrap_follower_send_action(cls: type) -> None:
    if getattr(cls.send_action, "_b601_safe_wrapped", False):
        return
    orig_send_action = cls.send_action

    @functools.wraps(orig_send_action)
    def wrapped_send_action(self, *args, **kwargs):
        if not getattr(self, "_in_b601_homing", False) and not getattr(self, "_in_safe_zero", False):
            self._b601_at_verified_zero = False
        return orig_send_action(self, *args, **kwargs)

    wrapped_send_action._b601_safe_wrapped = True
    cls.send_action = wrapped_send_action


def _wrap_follower_connect(cls: type) -> None:
    if getattr(cls.connect, "_b601_safe_wrapped", False):
        return
    orig_connect = cls.connect

    @functools.wraps(orig_connect)
    def wrapped_connect(self, *args, **kwargs):
        result = orig_connect(self, *args, **kwargs)
        self._b601_at_verified_zero = False
        if _AUTO_HOME_ON_CONNECT and not getattr(self, "_skip_safe_zero_on_disconnect", False):
            try:
                if _is_follower_at_zero(
                    self,
                    arm_tol_deg=2.0,
                    gripper_tol_deg=1.5,
                    require_verified_flag=False,
                ):
                    self._b601_at_verified_zero = True
                    _safe_print("\n[启动连接] 检测到 B601 从臂已处于 7 轴零位，跳过重复预回零。")
                else:
                    home_follower_to_zero(
                        self,
                        reason="启动连接预回零",
                        skip_if_verified=False,
                        reraise_keyboard_interrupt=True,
                    )
            except BaseException:
                safe_disconnect(self)
                raise
        return result

    wrapped_connect._b601_safe_wrapped = True
    cls.connect = wrapped_connect


def _wrap_rs_gripper_torque(cls: type) -> None:
    if getattr(cls.mit_output_torque_limit, "_b601_safe_wrapped", False):
        return
    orig_fn = cls.mit_output_torque_limit

    @functools.wraps(orig_fn)
    def wrapped_mit_output_torque_limit(self, motor, pos_target):
        native = orig_fn(self, motor, pos_target)
        if getattr(self, "_homing_zero_servo", None) is None or native is None:
            return native
        try:
            from evo_rlt.adapters.lerobot.rebot.zero_servo import corrected_gripper_torque

            return corrected_gripper_torque(self, motor, pos_target, native)
        except Exception:
            return native

    wrapped_mit_output_torque_limit._b601_safe_wrapped = True
    cls.mit_output_torque_limit = wrapped_mit_output_torque_limit


def _wrap_follower_configure(cls: type) -> None:
    if getattr(cls.configure, "_b601_safe_wrapped", False):
        return
    orig_configure = cls.configure

    @functools.wraps(orig_configure)
    def wrapped_configure(self, *args, **kwargs):
        if getattr(self, "motor_type", None) == "rs" and getattr(self, "bus", None) is not None:
            return _configure_robstride_without_zero_gate(self)
        return orig_configure(self, *args, **kwargs)

    wrapped_configure._b601_safe_wrapped = True
    cls.configure = wrapped_configure


def _wrap_record_loop(orig_record_loop: Any) -> Any:
    if getattr(orig_record_loop, "_b601_safe_wrapped", False):
        return orig_record_loop

    @functools.wraps(orig_record_loop)
    def safe_record_loop(*args, **kwargs):
        robot = kwargs.get("robot", args[0] if args else None)
        events = kwargs.get("events") or {}
        policy = kwargs.get("policy")
        teleop = kwargs.get("teleop")
        preprocessor = kwargs.get("preprocessor")
        postprocessor = kwargs.get("postprocessor")
        interpolator = kwargs.get("interpolator")
        dataset = kwargs.get("dataset")

        if (
            _AUTO_HOME_ON_CONNECT
            and robot is not None
            and hasattr(robot, "safe_zero")
            and getattr(robot, "bus", None) is not None
            and not events.get("stop_recording", False)
        ):
            if policy is not None:
                ep_num = int(getattr(dataset, "num_episodes", 0) or 0) + 1
                home_follower_to_zero(
                    robot,
                    reason=f"第 {ep_num} 集推理前自动回零",
                    skip_if_verified=True,
                    reraise_keyboard_interrupt=True,
                )
                for comp in (policy, preprocessor, postprocessor, interpolator):
                    reset_fn = getattr(comp, "reset", None)
                    if callable(reset_fn):
                        reset_fn()
            elif teleop is None:
                home_follower_to_zero(
                    robot,
                    reason="回合结束环境重置自动回零",
                    skip_if_verified=True,
                    reraise_keyboard_interrupt=True,
                )

        return orig_record_loop(*args, **kwargs)

    safe_record_loop._b601_safe_wrapped = True
    return safe_record_loop


def _shutdown_rerun_safely() -> None:
    try:
        import rerun as rr
    except BaseException:
        return
    if hasattr(rr, "rerun_shutdown"):
        try:
            rr.rerun_shutdown()
        except BaseException:
            pass


def install_safety_patches(target_modules: tuple[str, ...] | None = None) -> None:
    """Register plugins and install signal-safe shutdown hooks (idempotent per target)."""
    if "core" not in _PATCHED_TARGETS:
        try:
            from evo_rlt.adapters.lerobot import register as _register_evo_rlt

            _register_evo_rlt()
        except ImportError:
            pass

        from lerobot.utils.import_utils import register_third_party_plugins

        register_third_party_plugins()

        try:
            from lerobot_robot_seeed_b601.seeed_b601_follower import SeeedB601FollowerBase

            _wrap_init_tracker(SeeedB601FollowerBase, _TRACKED_ROBOTS)
            _wrap_follower_configure(SeeedB601FollowerBase)
            _wrap_follower_connect(SeeedB601FollowerBase)
            _wrap_follower_send_action(SeeedB601FollowerBase)
            SeeedB601FollowerBase.disconnect = safe_disconnect
        except ImportError:
            pass

        try:
            from lerobot_robot_seeed_b601.seeed_b601_rs_follower import SeeedB601RSFollower

            _wrap_rs_gripper_torque(SeeedB601RSFollower)
        except ImportError:
            pass

        try:
            from lerobot_teleoperator_rebot_arm_102.rebot_arm_102_leader import RebotArm102Leader

            _wrap_init_tracker(RebotArm102Leader, _TRACKED_TELEOPS)
            RebotArm102Leader.disconnect = safe_leader_disconnect
        except ImportError:
            pass

        import lerobot.robots as robots_mod
        import lerobot.teleoperators as teleops_mod
        from lerobot.datasets import video_utils
        from lerobot.utils import utils as lerobot_utils

        robots_mod.make_robot_from_config = _wrap_factory(robots_mod.make_robot_from_config, _TRACKED_ROBOTS)
        teleops_mod.make_teleoperator_from_config = _wrap_factory(
            teleops_mod.make_teleoperator_from_config, _TRACKED_TELEOPS
        )
        try:
            from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

            _wrap_opencv_camera_usb_recovery(OpenCVCamera)
        except ImportError:
            pass

        lerobot_utils.log_say = _wrap_log_say(lerobot_utils.log_say)
        _wrap_video_manager_exit(video_utils.VideoEncodingManager)
        _PATCHED_TARGETS.add("core")

    targets = target_modules or tuple(COMMANDS.values())
    for mod_name in targets:
        if mod_name in _PATCHED_TARGETS:
            continue
        script_mod = importlib.import_module(mod_name)
        if hasattr(script_mod, "make_robot_from_config"):
            script_mod.make_robot_from_config = _wrap_factory(
                script_mod.make_robot_from_config, _TRACKED_ROBOTS
            )
        if hasattr(script_mod, "make_teleoperator_from_config"):
            script_mod.make_teleoperator_from_config = _wrap_factory(
                script_mod.make_teleoperator_from_config, _TRACKED_TELEOPS
            )
        if hasattr(script_mod, "log_say"):
            script_mod.log_say = _wrap_log_say(script_mod.log_say)
        if hasattr(script_mod, "VideoEncodingManager"):
            _wrap_video_manager_exit(script_mod.VideoEncodingManager)
        if hasattr(script_mod, "record_loop"):
            script_mod.record_loop = _wrap_record_loop(script_mod.record_loop)
        _PATCHED_TARGETS.add(mod_name)


def _cleanup_tracked_devices(shutdown_rerun: bool = True) -> None:
    """Fallback cleanup guaranteeing tracked arms disable even if upstream finally aborted."""
    with protect_shutdown_cleanup():
        for robot in list(_TRACKED_ROBOTS):
            try:
                bus = getattr(robot, "bus", None)
                cams = getattr(robot, "cameras", {}) or {}
                has_cams = any(
                    getattr(cam, "is_connected", False) or getattr(cam, "thread", None) is not None
                    for cam in cams.values()
                )
                if bus is not None or has_cams:
                    if hasattr(robot, "motors") and hasattr(robot, "safe_zero"):
                        safe_disconnect(robot)
                    else:
                        robot.disconnect()
            except BaseException as exc:
                logger.warning("Fallback robot cleanup error: %s", exc)

        for teleop in list(_TRACKED_TELEOPS):
            try:
                if getattr(teleop, "bus", None) is not None:
                    safe_leader_disconnect(teleop)
            except BaseException as exc:
                logger.warning("Fallback teleop cleanup error: %s", exc)

        if shutdown_rerun:
            _shutdown_rerun_safely()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="b601_safe_cli.py",
        description=(
            "Safe B601 wrapper around lerobot check-policy/delete-episodes/home/teleoperate/record/replay "
            "with guaranteed Ctrl+C homing & disable."
        ),
        add_help=False,
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("check-policy", "delete-episodes", "home", *sorted(COMMANDS)),
    )
    return parser


def _try_delegate_external_reset_home(rest: list[str]) -> int | None:
    """Delegate standard follower1@can0 homing to existing reset_b601.sh when installed."""
    if _EXTERNAL_RESET_B601_SH is None or not _EXTERNAL_RESET_B601_SH.is_file():
        return None

    defaults = {
        "--robot.type": "seeed_b601_rs_follower",
        "--robot.port": "can0",
        "--robot.id": "follower1",
        "--robot.can_adapter": "socketcan",
    }
    forwarded: list[str] = []
    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "--config_path" or tok.startswith("--config_path="):
            return None
        if tok.startswith("--robot."):
            if "=" in tok:
                opt, val = tok.split("=", 1)
                idx += 1
            else:
                if idx + 1 >= len(rest):
                    return None
                opt, val = tok, rest[idx + 1]
                idx += 2
            if opt in defaults and val != defaults[opt]:
                return None
            if opt not in defaults:
                return None
            continue
        forwarded.append(tok)
        idx += 1

    if "--check" not in forwarded and "--execute" not in forwarded:
        forwarded.append("--execute")

    env = {**os.environ, "PYTHON_BIN": sys.executable}
    proc = subprocess.run(["bash", str(_EXTERNAL_RESET_B601_SH), *forwarded], env=env)
    return int(proc.returncode)


def _run_home(rest: list[str]) -> int:
    """Connect, run safe_zero homing without opening cameras, then disable all 7 axes and close CAN."""
    if any(flag in rest for flag in ("-h", "--help")):
        print(
            "usage: b601_safe_cli.py home --robot.type=seeed_b601_rs_follower "
            "--robot.port=can0 --robot.id=follower1 --robot.can_adapter=socketcan"
        )
        return 0

    delegated_rc = _try_delegate_external_reset_home(rest)
    if delegated_rc is not None:
        return delegated_rc

    global _AUTO_HOME_ON_CONNECT
    _AUTO_HOME_ON_CONNECT = False
    install_safety_patches(())
    import draccus
    import lerobot.robots as robots_mod
    from lerobot.configs import parser
    from lerobot.robots.config import RobotConfig

    _HomeCliConfig = make_dataclass("_HomeCliConfig", [("robot", RobotConfig)])

    _TRACKED_ROBOTS.clear()
    _TRACKED_TELEOPS.clear()

    prev_argv = sys.argv
    sys.argv = ["b601-safe-home", *rest]
    exit_code = 0
    try:
        config_path_cli = parser.parse_arg("config_path", rest)
        cli_args = parser.filter_arg("config_path", rest) if config_path_cli else list(rest)
        cfg = draccus.parse(config_class=_HomeCliConfig, config_path=config_path_cli, args=cli_args)
        if hasattr(cfg.robot, "cameras"):
            cfg.robot.cameras = {}
        robot = robots_mod.make_robot_from_config(cfg.robot)
        if not getattr(robot, "calibration", None):
            raise RuntimeError("Calibration file not found; run lerobot-calibrate before homing.")
        robot.connect(calibrate=False)
    except KeyboardInterrupt:
        exit_code = 130
    except SystemExit as exc:
        code = exc.code
        if code is None:
            exit_code = 0
        elif isinstance(code, int):
            exit_code = code
        else:
            print(code, file=sys.stderr)
            exit_code = 1
    finally:
        sys.argv = prev_argv
        _cleanup_tracked_devices(shutdown_rerun=False)
    return exit_code


def _parse_check_policy_args(rest: list[str]) -> argparse.Namespace:
    """Parse flags for offline policy verification without touching hardware."""
    parser = argparse.ArgumentParser(
        prog="b601_safe_cli.py check-policy",
        description="Offline policy load, synthetic forward pass, and optional dataset open-loop check without hardware.",
    )
    parser.add_argument("--policy.path", "--policy-path", dest="policy_path", required=True)
    parser.add_argument("--policy.device", "--device", dest="device", default="cuda")
    parser.add_argument("--task", "--dataset.single_task", dest="task", default="Unscrew the light bulb")
    parser.add_argument("--dataset.root", "--dataset-root", dest="dataset_root", default=None)
    parser.add_argument("--dataset.repo_id", "--dataset-repo-id", dest="dataset_repo_id", default="local/check_policy")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=4)
    return parser.parse_args(rest)


def _run_synthetic_check(policy: Any, pre: Any, post: Any, cfg: Any, task: str, device: str, torch_mod: Any):
    """Verify finite action-chunk inference on zeroed inputs and measure chunk latency."""
    use_cuda = device.startswith("cuda") and torch_mod.cuda.is_available()
    if use_cuda:
        torch_mod.cuda.reset_peak_memory_stats()

    batch: dict[str, Any] = {"task": [task]}
    for key, feat in (getattr(cfg, "input_features", None) or {}).items():
        batch[key] = torch_mod.zeros((1, *feat.shape), dtype=torch_mod.float32)

    with torch_mod.inference_mode():
        out = post(policy.predict_action_chunk(pre(dict(batch))))
    if use_cuda:
        torch_mod.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        with torch_mod.inference_mode():
            out = post(policy.predict_action_chunk(pre(dict(batch))))
        if use_cuda:
            torch_mod.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

    expected_dim = cfg.output_features["action"].shape[-1]
    if out.ndim != 3 or out.shape[0] != 1 or out.shape[-1] != expected_dim:
        raise AssertionError(f"Unexpected action chunk shape {tuple(out.shape)}; expected (1, T, {expected_dim})")
    if not bool(torch_mod.isfinite(out).all()):
        raise AssertionError("Non-finite values in synthetic action chunk output")

    peak_vram_gib = round(torch_mod.cuda.max_memory_allocated() / (2 ** 30), 3) if use_cuda else 0.0
    return list(out.shape), round(sum(latencies_ms) / len(latencies_ms), 2), peak_vram_gib


def _run_dataset_open_loop_check(
    policy: Any,
    pre: Any,
    post: Any,
    cfg: Any,
    dataset_root: str,
    repo_id: str,
    episode: int,
    num_samples: int,
    default_task: str,
    chunk_len: int,
    torch_mod: Any,
) -> dict[str, Any]:
    """Run open-loop inference on real demonstration frames if dataset directory exists."""
    ds_dir = Path(dataset_root).expanduser()
    if not ds_dir.is_dir():
        return {"skipped": True, "reason": f"Dataset root not found: {ds_dir}"}

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=repo_id, root=str(ds_dir), video_backend="pyav")
    ep_indices = [i for i, ep in enumerate(ds.hf_dataset["episode_index"]) if int(ep) == episode]
    if not ep_indices:
        raise ValueError(f"Episode {episode} not found in dataset {ds_dir}")

    usable = ep_indices[:-chunk_len] if len(ep_indices) > chunk_len else ep_indices[:1]
    count = max(1, min(num_samples, len(usable)))
    if count == 1:
        chosen = [usable[0]]
    else:
        chosen = [usable[(k * (len(usable) - 1)) // (count - 1)] for k in range(count)]

    step0_arm_mae: list[float] = []
    step0_grip_mae: list[float] = []
    chunk_arm_mae: list[float] = []
    chunk_grip_mae: list[float] = []

    for idx in chosen:
        sample = ds[int(idx)]
        obs_batch: dict[str, Any] = {"task": [sample.get("task", default_task)]}
        for key in (getattr(cfg, "input_features", None) or {}):
            val = sample[key]
            obs_batch[key] = val.unsqueeze(0) if hasattr(val, "unsqueeze") and val.ndim in (1, 3) else val

        with torch_mod.inference_mode():
            pred_chunk = post(policy.predict_action_chunk(pre(obs_batch)))[0].detach().cpu().float()
        if not bool(torch_mod.isfinite(pred_chunk).all()):
            raise AssertionError(f"Non-finite open-loop prediction at dataset index {idx}")

        avail_steps = min(pred_chunk.shape[0], ep_indices[-1] - int(idx) + 1)
        gt_chunk = torch_mod.stack(
            [torch_mod.as_tensor(ds.hf_dataset[int(idx) + k]["action"], dtype=torch_mod.float32) for k in range(avail_steps)]
        )
        err = (pred_chunk[:avail_steps] - gt_chunk).abs()
        step0_arm_mae.append(float(err[0, :-1].mean()))
        step0_grip_mae.append(float(err[0, -1].mean()))
        chunk_arm_mae.append(float(err[:, :-1].mean()))
        chunk_grip_mae.append(float(err[:, -1].mean()))

    return {
        "dataset_root": str(ds_dir),
        "episode": episode,
        "num_samples": len(chosen),
        "sample_indices": chosen,
        "mean_step0_arm_mae": round(sum(step0_arm_mae) / len(step0_arm_mae), 4),
        "mean_step0_gripper_mae": round(sum(step0_grip_mae) / len(step0_grip_mae), 4),
        "mean_chunk_arm_mae": round(sum(chunk_arm_mae) / len(chunk_arm_mae), 4),
        "mean_chunk_gripper_mae": round(sum(chunk_grip_mae) / len(chunk_grip_mae), 4),
    }


def _run_check_policy(rest: list[str]) -> int:
    """Load a policy offline and run synthetic + optional dataset open-loop inference without hardware."""
    args = _parse_check_policy_args(rest)
    raw_policy = Path(args.policy_path).expanduser()
    if raw_policy.is_dir():
        resolved_path = str(raw_policy.resolve())
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    else:
        resolved_path = args.policy_path

    global _AUTO_HOME_ON_CONNECT
    _AUTO_HOME_ON_CONNECT = False
    install_safety_patches(())
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    _TRACKED_ROBOTS.clear()
    _TRACKED_TELEOPS.clear()

    cfg = PreTrainedConfig.from_pretrained(resolved_path)
    cfg.device = args.device
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=resolved_path,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    policy = get_policy_class(cfg.type).from_pretrained(resolved_path, config=cfg)
    policy.eval()

    chunk_shape, mean_latency_ms, peak_vram_gib = _run_synthetic_check(
        policy, pre, post, cfg, args.task, args.device, torch
    )
    summary: dict[str, Any] = {
        "status": "ok",
        "hardware_connected": False,
        "policy_type": cfg.type,
        "policy_path": resolved_path,
        "use_relative_actions": bool(getattr(cfg, "use_relative_actions", False)),
        "chunk_shape": chunk_shape,
        "mean_chunk_latency_ms": mean_latency_ms,
        "peak_vram_gib": peak_vram_gib,
    }
    if args.dataset_root:
        summary["dataset_open_loop"] = _run_dataset_open_loop_check(
            policy,
            pre,
            post,
            cfg,
            args.dataset_root,
            args.dataset_repo_id,
            args.episode,
            args.num_samples,
            args.task,
            int(chunk_shape[1]),
            torch,
        )

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def _parse_episode_indices(raw: str) -> list[int]:
    """Parse `--episode_indices` from a JSON list (`'[18]'`) or comma-separated ints (`'4,18'`)."""
    text = raw.strip()
    if not text:
        raise ValueError("episode_indices must not be empty")
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON for episode_indices: {raw!r}") from exc
        if not isinstance(parsed, list):
            raise ValueError(f"episode_indices must be a list of integers, got {raw!r}")
        items = parsed
    else:
        tokens = [tok.strip() for tok in text.split(",")]
        if any(not tok for tok in tokens):
            raise ValueError(f"Invalid episode_indices list: {raw!r}")
        items = []
        for tok in tokens:
            try:
                items.append(int(tok))
            except ValueError as exc:
                raise ValueError(f"Invalid integer in episode_indices: {tok!r}") from exc

    indices: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"Episode indices must be non-negative integers, got {item!r}")
        indices.append(item)
    if not indices:
        raise ValueError("episode_indices must contain at least one episode index")
    return sorted(set(indices))


def _parse_delete_episodes_args(rest: list[str]) -> argparse.Namespace:
    """Parse flags for atomic dataset episode deletion."""
    parser = argparse.ArgumentParser(
        prog="b601_safe_cli.py delete-episodes",
        description="Safely delete episodes using staged build + verification before updating the target directory.",
    )
    parser.add_argument("--repo_id", "--repo-id", "--dataset.repo_id", dest="repo_id", required=True)
    parser.add_argument("--root", "--dataset.root", dest="root", default=None)
    parser.add_argument(
        "--episode_indices",
        "--episode-indices",
        "--operation.episode_indices",
        dest="episode_indices",
        required=True,
    )
    parser.add_argument("--operation.type", dest="operation_type", default="delete_episodes")
    parser.add_argument("--new_repo_id", "--new-repo-id", dest="new_repo_id", default=None)
    parser.add_argument("--new_root", "--new-root", dest="new_root", default=None)
    return parser.parse_args(rest)


def _safe_copy_and_reindex_videos(
    src_dataset: Any,
    dst_meta: Any,
    episode_mapping: dict[int, int],
    vcodec: str = "libsvtav1",
    pix_fmt: str = "yuv420p",
) -> dict[int, dict[str, Any]]:
    """Copy or re-encode videos while trimming unreferenced trailing frames beyond parquet `length`."""
    from tqdm import tqdm
    from lerobot.datasets import dataset_tools

    if src_dataset.meta.episodes is None:
        src_dataset.meta.episodes = dataset_tools.load_episodes(src_dataset.meta.root)

    episodes_video_metadata: dict[int, dict[str, Any]] = {new_idx: {} for new_idx in episode_mapping.values()}
    codec_map = {"av1": "libsvtav1", "h264": "libx264", "hevc": "libx265"}
    features = getattr(src_dataset.meta, "features", None) or {}

    for video_key in src_dataset.meta.video_keys:
        if dst_meta.video_path is None:
            raise ValueError("Destination metadata has no video_path defined")

        file_to_episodes: dict[tuple[int, int], list[int]] = {}
        for old_idx in episode_mapping:
            src_ep = src_dataset.meta.episodes[old_idx]
            file_key = (
                src_ep[f"videos/{video_key}/chunk_index"],
                src_ep[f"videos/{video_key}/file_index"],
            )
            file_to_episodes.setdefault(file_key, []).append(old_idx)

        feat_info = (features.get(video_key, {}) or {}).get("info") or {}
        codec_name = feat_info.get("video.codec")
        ep_vcodec = codec_map.get(str(codec_name).lower(), vcodec) if codec_name else vcodec

        for (src_chunk_idx, src_file_idx), episodes_in_file in tqdm(
            sorted(file_to_episodes.items()), desc=f"Processing {video_key} video files"
        ):
            all_episodes_in_file = [
                ep_idx
                for ep_idx in range(src_dataset.meta.total_episodes)
                if src_dataset.meta.episodes[ep_idx].get(f"videos/{video_key}/chunk_index") == src_chunk_idx
                and src_dataset.meta.episodes[ep_idx].get(f"videos/{video_key}/file_index") == src_file_idx
            ]

            assert src_dataset.meta.video_path is not None
            src_video_path = src_dataset.root / src_dataset.meta.video_path.format(
                video_key=video_key, chunk_index=src_chunk_idx, file_index=src_file_idx
            )
            dst_video_path = dst_meta.root / dst_meta.video_path.format(
                video_key=video_key, chunk_index=src_chunk_idx, file_index=src_file_idx
            )
            dst_video_path.parent.mkdir(parents=True, exist_ok=True)

            if set(all_episodes_in_file) == set(episodes_in_file):
                shutil.copy(src_video_path, dst_video_path)
                for old_idx in episodes_in_file:
                    new_idx = episode_mapping[old_idx]
                    src_ep = src_dataset.meta.episodes[old_idx]
                    episodes_video_metadata[new_idx][f"videos/{video_key}/chunk_index"] = src_chunk_idx
                    episodes_video_metadata[new_idx][f"videos/{video_key}/file_index"] = src_file_idx
                    episodes_video_metadata[new_idx][f"videos/{video_key}/from_timestamp"] = src_ep[
                        f"videos/{video_key}/from_timestamp"
                    ]
                    episodes_video_metadata[new_idx][f"videos/{video_key}/to_timestamp"] = src_ep[
                        f"videos/{video_key}/to_timestamp"
                    ]
                continue

            sorted_keep_episodes = sorted(episodes_in_file, key=lambda x: episode_mapping[x])
            episodes_to_keep_ranges: list[tuple[int, int]] = []
            for old_idx in sorted_keep_episodes:
                src_ep = src_dataset.meta.episodes[old_idx]
                ep_len = int(src_ep["length"])
                from_frame = round(float(src_ep[f"videos/{video_key}/from_timestamp"]) * src_dataset.meta.fps)
                raw_to_frame = round(float(src_ep[f"videos/{video_key}/to_timestamp"]) * src_dataset.meta.fps)
                span_frames = raw_to_frame - from_frame
                if span_frames < ep_len:
                    raise ValueError(
                        f"Episode {old_idx} ({video_key}) video span {span_frames} < parquet length {ep_len}"
                    )
                if span_frames > ep_len:
                    overhang = span_frames - ep_len
                    logger.warning(
                        "[delete-episodes] Episode %d (%s) video span %d > parquet length %d; trimming %d trailing unreferenced frames",
                        old_idx,
                        video_key,
                        span_frames,
                        ep_len,
                        overhang,
                    )
                    _safe_print(
                        f"[delete-episodes] Episode {old_idx} ({video_key}) video span {span_frames} > "
                        f"parquet length {ep_len}; trimming {overhang} trailing unreferenced frames"
                    )
                episodes_to_keep_ranges.append((from_frame, from_frame + ep_len))

            dataset_tools._keep_episodes_from_video_with_av(
                src_video_path,
                dst_video_path,
                episodes_to_keep_ranges,
                src_dataset.meta.fps,
                ep_vcodec,
                pix_fmt,
            )

            cumulative_ts = 0.0
            for old_idx in sorted_keep_episodes:
                new_idx = episode_mapping[old_idx]
                ep_len = int(src_dataset.meta.episodes[old_idx]["length"])
                ep_duration = ep_len / src_dataset.meta.fps
                episodes_video_metadata[new_idx][f"videos/{video_key}/chunk_index"] = src_chunk_idx
                episodes_video_metadata[new_idx][f"videos/{video_key}/file_index"] = src_file_idx
                episodes_video_metadata[new_idx][f"videos/{video_key}/from_timestamp"] = cumulative_ts
                episodes_video_metadata[new_idx][f"videos/{video_key}/to_timestamp"] = cumulative_ts + ep_duration
                cumulative_ts += ep_duration

    return episodes_video_metadata


def _run_delete_episodes(rest: list[str]) -> int:
    """Atomically delete specified episodes in a staging directory and verify before committing."""
    args = _parse_delete_episodes_args(rest)
    if args.operation_type != "delete_episodes":
        raise ValueError(f"Unsupported operation.type {args.operation_type!r}; expected 'delete_episodes'")
    episode_indices = _parse_episode_indices(args.episode_indices)

    from lerobot.datasets import dataset_tools
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    lerobot_home = getattr(dataset_tools, "HF_LEROBOT_HOME", None)
    if lerobot_home is None:
        from lerobot.utils.constants import HF_LEROBOT_HOME as lerobot_home

    src_root = Path(args.root).expanduser() if args.root else (Path(lerobot_home) / args.repo_id)
    dst_repo_id = args.new_repo_id or args.repo_id
    dst_root = (
        Path(args.new_root).expanduser()
        if args.new_root
        else (src_root if not args.new_repo_id else (Path(lerobot_home) / dst_repo_id))
    )
    in_place = dst_root.resolve() == src_root.resolve()

    info_path = src_root / "meta" / "info.json"
    data_dir = src_root / "data"
    total_ep_meta = 0
    if info_path.is_file():
        try:
            total_ep_meta = int(json.loads(info_path.read_text(encoding="utf-8")).get("total_episodes", 0))
        except (OSError, ValueError, TypeError):
            total_ep_meta = 0
    if not info_path.is_file() or not data_dir.is_dir() or total_ep_meta <= 0:
        backup_hint = src_root.with_name(src_root.name + "_old")
        raise RuntimeError(
            f"Source dataset {src_root} is incomplete or empty (total_episodes={total_ep_meta}); "
            f"refusing to modify or overwrite backup {backup_hint}."
        )
    if not in_place and dst_root.exists():
        raise FileExistsError(f"Destination {dst_root} already exists")

    src_dataset = LeRobotDataset(args.repo_id, root=src_root, video_backend="pyav")
    total_episodes = int(src_dataset.meta.total_episodes)
    invalid = sorted(set(episode_indices) - set(range(total_episodes)))
    if invalid:
        raise ValueError(f"Invalid episode indices {invalid} for dataset with {total_episodes} episodes")

    delete_set = set(episode_indices)
    kept_indices = [i for i in range(total_episodes) if i not in delete_set]
    if not kept_indices:
        raise ValueError("Cannot delete all episodes from dataset")

    if src_dataset.meta.episodes is None:
        src_dataset.meta.episodes = dataset_tools.load_episodes(src_dataset.meta.root)
    expected_episodes = len(kept_indices)
    expected_frames = sum(int(src_dataset.meta.episodes[i]["length"]) for i in kept_indices)

    dst_root.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = dst_root.parent / f".{dst_root.name}.edit_tmp_{os.getpid()}_{int(time.time() * 1000)}"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    backup_root: Path | None = None
    orig_copy_videos = dataset_tools._copy_and_reindex_videos
    try:
        dataset_tools._copy_and_reindex_videos = _safe_copy_and_reindex_videos
        dataset_tools.delete_episodes(
            src_dataset,
            episode_indices=episode_indices,
            output_dir=tmp_root,
            repo_id=dst_repo_id,
        )
        dataset_tools._copy_and_reindex_videos = orig_copy_videos

        verify_ds = LeRobotDataset(dst_repo_id, root=tmp_root, video_backend="pyav")
        if int(verify_ds.meta.total_episodes) != expected_episodes:
            raise RuntimeError(
                f"Staged dataset total_episodes={verify_ds.meta.total_episodes} != expected {expected_episodes}"
            )
        if int(verify_ds.meta.total_frames) != expected_frames or len(verify_ds) != expected_frames:
            raise RuntimeError(
                f"Staged dataset frames ({verify_ds.meta.total_frames} / {len(verify_ds)}) != expected {expected_frames}"
            )
        _ = verify_ds[0]
        _ = verify_ds[expected_frames - 1]

        with protect_shutdown_cleanup():
            if in_place:
                backup_root = src_root.with_name(src_root.name + "_old")
                prev_old = src_root.parent / f".{src_root.name}.prev_old_{os.getpid()}"
                if prev_old.exists():
                    shutil.rmtree(prev_old)
                if backup_root.exists():
                    shutil.move(str(backup_root), str(prev_old))
                try:
                    shutil.move(str(src_root), str(backup_root))
                    shutil.move(str(tmp_root), str(dst_root))
                except BaseException:
                    if not src_root.exists() and backup_root.exists():
                        shutil.move(str(backup_root), str(src_root))
                    if not backup_root.exists() and prev_old.exists():
                        shutil.move(str(prev_old), str(backup_root))
                    raise
                if prev_old.exists():
                    shutil.rmtree(prev_old, ignore_errors=True)
            else:
                shutil.move(str(tmp_root), str(dst_root))
    finally:
        dataset_tools._copy_and_reindex_videos = orig_copy_videos
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    summary = {
        "status": "ok",
        "repo_id": dst_repo_id,
        "deleted_episodes": episode_indices,
        "total_episodes": expected_episodes,
        "total_frames": expected_frames,
        "output_dir": str(dst_root),
        "backup_dir": str(backup_root) if backup_root is not None else None,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def _extract_cli_option(args: list[str], flag: str) -> str | None:
    """Return the last CLI option value for `--flag=value` or `--flag value`."""
    prefix = f"{flag}="
    value: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith(prefix):
            value = arg[len(prefix):]
        elif arg == flag and i + 1 < len(args):
            value = args[i + 1]
            i += 1
        i += 1
    return value


def _is_resume_requested(args: list[str]) -> bool:
    """Return True when `--resume` enables resuming an existing dataset."""
    resumed = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith("--resume="):
            raw = arg.split("=", 1)[1].strip().lower()
            resumed = raw not in ("0", "false", "no", "n", "off", "")
        elif arg == "--resume":
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                raw = args[i + 1].strip().lower()
                resumed = raw not in ("0", "false", "no", "n", "off")
                i += 1
            else:
                resumed = True
        i += 1
    return resumed


def _is_aborted_empty_dataset_dir(root: Path) -> bool:
    """Return True only when `root` is a 0-episode/0-frame skeleton with no recorded media."""
    if root.is_symlink() or not root.is_dir():
        return False
    entries = list(root.rglob("*"))
    if any(entry.is_symlink() for entry in entries):
        return False
    files = [entry for entry in entries if not entry.is_dir()]
    info_path = root / "meta" / "info.json"
    if set(files) - {info_path}:
        return False
    if info_path.is_file():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if not isinstance(info, dict):
                return False
            if int(info.get("total_episodes", -1)) != 0 or int(info.get("total_frames", -1)) != 0:
                return False
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    return True


def _cleanup_aborted_empty_dataset_if_needed(command: str, rest: list[str], *, label: str) -> bool:
    """Remove an aborted 0-episode/0-frame dataset skeleton on non-resume `record` runs."""
    if command != "record" or _is_resume_requested(rest):
        return False
    raw_root = _extract_cli_option(rest, "--dataset.root")
    if not raw_root:
        return False
    root = Path(raw_root).expanduser()
    if not _is_aborted_empty_dataset_dir(root):
        return False
    try:
        shutil.rmtree(root)
    except OSError as exc:
        logger.warning("Failed to clean aborted 0-episode dataset %s: %s", root, exc)
        return False
    _safe_print(f"[{label}] 已自动清理未采集任何帧的 0 集空目录: {root}")
    return True


def run_cli(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        _build_parser().print_help()
        print(
            "\nPass remaining flags after the subcommand (e.g. `check-policy --help`, "
            "`delete-episodes --help`, `record --help`, or `home --help`)."
        )
        return 0

    command = args[0]
    if command == "check-policy":
        return _run_check_policy(args[1:])
    if command == "delete-episodes":
        return _run_delete_episodes(args[1:])
    if command == "home":
        return _run_home(args[1:])
    if command not in COMMANDS:
        print(
            f"Unsupported command {command!r}. Choose from: check-policy, delete-episodes, home, {', '.join(COMMANDS)}",
            file=sys.stderr,
        )
        return 2

    rest = args[1:]
    target_name = COMMANDS[command]
    install_safety_patches((target_name,))
    target_mod = importlib.import_module(target_name)

    _TRACKED_ROBOTS.clear()
    _TRACKED_TELEOPS.clear()

    prev_argv = sys.argv
    sys.argv = [f"lerobot-{command}", *rest]
    help_only = any(flag in rest for flag in ("-h", "--help"))
    if not help_only:
        _cleanup_aborted_empty_dataset_if_needed(command, rest, label="数据集自检")
    global _AUTO_HOME_ON_CONNECT
    _AUTO_HOME_ON_CONNECT = not help_only
    exit_code = 0
    had_uncaught_exc = False
    try:
        target_mod.main()
    except KeyboardInterrupt:
        had_uncaught_exc = True
        exit_code = 130
    except SystemExit as exc:
        code = exc.code
        if code is None:
            exit_code = 0
        elif isinstance(code, int):
            exit_code = code
        else:
            print(code, file=sys.stderr)
            exit_code = 1
    except BaseException:
        had_uncaught_exc = True
        raise
    finally:
        sys.argv = prev_argv
        _cleanup_tracked_devices(shutdown_rerun=not help_only)
        if not help_only and (had_uncaught_exc or exit_code != 0):
            _cleanup_aborted_empty_dataset_if_needed(command, rest, label="安全退出")
        _AUTO_HOME_ON_CONNECT = False
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_cli())
