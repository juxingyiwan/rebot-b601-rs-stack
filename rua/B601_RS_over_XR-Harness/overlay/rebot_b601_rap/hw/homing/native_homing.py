"""ReBot B601-RS native homing sequence with forward-checked clearance.

Provides feedback-gated homing and arrival verification over the B601 monitor.
No robot, CAN controller, camera or motor is constructed by this module.
"""
import logging
import math
import time
from types import SimpleNamespace
import numpy as np
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
from .zero_servo import MAX_REFINEMENT_S, ZERO_PRECISION_DEG, zero_gripper_session
def motor_fault_reason(robot, monitor=None):
    """A later healthy sample cannot authorize homing after a motor fault."""
    monitor = monitor if monitor is not None else getattr(robot, '_feedback_monitor', None)
    reason = getattr(robot, '_motor_fault_reason', None)
    if (getattr(monitor, 'shutdown_only', False)
            and getattr(monitor, '_shutdown_home_authorized', False)
            and getattr(monitor, 'fault_kind', None) == 'stale'
            and not getattr(monitor, 'permanent_error', None)
            and reason in (None, monitor.error)):
        return None
    return getattr(monitor, 'permanent_error', None) or reason or getattr(monitor, 'error', None)
from .home_geometry import B601HomeGeometry
import signal
import threading
from contextlib import contextmanager

ARM_TOLERANCE_DEG = 5.0
GRIPPER_TOLERANCE_DEG = 3.0

class HardwareError(RuntimeError):
    """Native homing/feedback failure."""


class HomingTimeout(BaseException):
    """Bypass driver Exception handlers; the adapter still disables in finally."""


_DEADLINE_LOCAL = threading.local()


def _check_cooperative_deadline():
    deadline = getattr(_DEADLINE_LOCAL, "deadline", None)
    if deadline is not None and time.monotonic() >= deadline:
        raise HomingTimeout("Native homing exceeded cooperative deadline")


@contextmanager
def homing_deadline(seconds):
    # Hard SIGALRM deadline on the Linux main thread; cooperative monotonic
    # deadline on gRPC worker threads so return_home() remains bounded without
    # crashing with "signal only works in main thread".
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        prev = getattr(_DEADLINE_LOCAL, "deadline", None)
        cand = time.monotonic() + float(seconds)
        _DEADLINE_LOCAL.deadline = cand if prev is None else min(prev, cand)
        try:
            yield
        finally:
            _DEADLINE_LOCAL.deadline = prev
        return
    if any(signal.getitimer(signal.ITIMER_REAL)):
        raise HardwareError("Cannot replace an active process alarm during homing")

    def expired(*_):
        raise HomingTimeout(f"Native homing exceeded {seconds:g}s")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class NativeHome:
    def __init__(self, robot, monitor, event, *, gripper_speed_deg_s=60., publish=None):
        if not math.isfinite(gripper_speed_deg_s) or gripper_speed_deg_s <= 0:
            raise ValueError('startup_gripper_speed_deg_s must be finite and positive')
        self.robot, self.monitor, self.event, self.publish = robot, monitor, event, publish
        self.directions = np.array([robot.config.joint_directions[j] for j in JOINTS], dtype=float)
        self.limits = np.array([robot.config.joint_limits[j] for j in JOINTS], dtype=float)
        if (not np.isfinite(self.directions).all() or np.any(self.directions == 0)
                or not np.isfinite(self.limits).all() or np.any(self.limits[:, 0] > 0)
                or np.any(self.limits[:, 1] < 0)):
            raise ValueError('Existing motor-zero targets must be within the native driver limits')
        self.shutdown_cfg = SimpleNamespace(home_timeout_s=65., arm_tolerance_deg=ARM_TOLERANCE_DEG, settle_s=.25)
        self.control = SimpleNamespace(startup_gripper_speed_deg_s=gripper_speed_deg_s, settle_gripper_deg=3.)
        self.feedback = SimpleNamespace(refresh=lambda: self._home_feedback(refresh=True))
        self._home_progress_state = None
        self._last_home_feedback = None
        self._last_zero_refinement = None
        self.last_target = None

    @property
    def _home_active(self):
        return getattr(self.robot, '_b601_home_active', False)

    @_home_active.setter
    def _home_active(self, value):
        self.robot._b601_home_active = value

    def inhibit_home(self, reason):
        self.robot._native_home_inhibited = reason
        logging.getLogger(__name__).warning("Homing inhibited: %s", reason)

    def _home_feedback(self, *, refresh=False):
        reason = getattr(self.robot, '_native_home_inhibited', None) or motor_fault_reason(self.robot, self.monitor)
        if reason:
            raise HardwareError(str(reason))
        if getattr(self.robot, '_emergency_disable_requested', False):
            raise HardwareError('Driver requested emergency disable; homing inhibited')
        state, status = self.monitor.refresh_disabled() if refresh else self.monitor.snapshot()
        state = np.asarray(state, dtype=float)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise HardwareError('Invalid feedback during native homing')
        feedback = state, status
        self._record_home_feedback(feedback)
        return feedback

    def _send(self, raw):
        observed, status = self._home_feedback()
        sent = self.robot.send_action(dict(zip((j+'.pos' for j in JOINTS), raw.tolist())))
        target = raw * self.directions
        if not np.allclose([sent[j+'.pos'] for j in JOINTS], target, atol=1e-5, rtol=0):
            raise HardwareError('Driver changed native homing targets')
        self.last_target = target.copy()
        self._event('native_home_command', observed=observed.tolist(), target_physical=target.tolist(), **status)
        if self.publish:
            try:self.publish(observed, sent)
            except Exception as exc:
                # Cameras/viewers are telemetry during homing. Their failure
                # must not inhibit a return validated by live motor feedback.
                self.publish=None
                self._event('home_telemetry_failed',reason=f'{type(exc).__name__}: {exc}')

    def _event(self, kind, **values):
        try:
            self.event(kind, **values)
        except Exception:
            pass  # Telemetry failures must not interrupt motor cleanup.

    def _home(self, control, *, phase="startup", preserve_gripper=False):
        """Use the existing calibrated zero for both startup and shutdown."""
        self._event(f"{phase}_home_started")
        self._last_home_feedback = None
        self._last_zero_refinement = None
        self._home_progress_state = dict(phase=phase, stage="native_arm", emitted=None)
        try:
            measured = self._native_home()
            if not preserve_gripper:
                self._home_progress_state.update(stage="gripper_close", emitted=None)
                with homing_deadline(self.shutdown_cfg.home_timeout_s):
                    measured, _ = self._home_feedback(refresh=True)
                    start = float(np.clip(measured[6], *self.limits[6]))
                    frames = max(1, math.ceil(abs(start) / control.startup_gripper_speed_deg_s * 30))
                    for i in range(1, frames + 1):
                        _check_cooperative_deadline()
                        self._home_feedback(refresh=True)
                        target = np.zeros(7)
                        target[6] = start * (1 - i / frames)
                        # Public send() stays closed to policy commands during cleanup.
                        self._send(target / self.directions)
                        time.sleep(1 / 30)
                    self._home_progress_state.update(stage="verify_zero", emitted=None)
                    measured = self._wait_home(control, phase=phase)
        except BaseException as exc:
            diagnostic = dict(
                phase=phase,
                stage=self._home_progress_state["stage"],
                error=f"{type(exc).__name__}: {exc}",
                last_feedback=self._last_home_feedback,
                refinement=self._last_zero_refinement,
            )
            # Preserve the last completed read. Do not perform CAN I/O after a timeout.
            exc.homing_context = diagnostic
            self._event("home_failed", **diagnostic)
            self.inhibit_home(
                f"{phase.capitalize()} home failed during {diagnostic['stage']}: {exc}"
            )
            raise
        finally:
            self._home_progress_state = None
        self._event(f"{phase}_home_complete", measured=measured)
        return measured


    def _record_home_feedback(self, feedback):
        """Record existing feedback without adding CAN reads or changing control."""
        progress = self._home_progress_state
        if progress is None:
            return
        try:
            now = time.monotonic()
            limits = [self.shutdown_cfg.arm_tolerance_deg] * 6 + [
                max(min(self.control.settle_gripper_deg, ZERO_PRECISION_DEG), GRIPPER_TOLERANCE_DEG)
            ]
            values = np.asarray(feedback[0], dtype=float)
            self._last_home_feedback = dict(
                phase=progress["phase"], stage=progress["stage"],
                feedback_monotonic=now, measured_physical_deg=values.tolist(),
                arm_error_deg=float(np.max(np.abs(values[:6]))),
                gripper_error_deg=float(abs(values[6])),
                tolerance_deg=limits,
                gripper_servo=dict(getattr(getattr(self.robot, "_homing_zero_servo", None), "last", {})),
                outside_tolerance=[
                    name for name, value, limit in zip(JOINTS, values, limits, strict=True)
                    if abs(value) > limit
                ],
            )
            if progress["emitted"] is None or now - progress["emitted"] >= 1.0:
                progress["emitted"] = now
                self._event("home_progress", **self._last_home_feedback)
                logging.getLogger(__name__).info(
                    "Homing %s/%s: arm=%.3fdeg, gripper=%.3fdeg, outside=%s",
                    progress["phase"], progress["stage"],
                    self._last_home_feedback["arm_error_deg"],
                    self._last_home_feedback["gripper_error_deg"],
                    self._last_home_feedback["outside_tolerance"],
                )
        except Exception:
            pass  # Diagnostics must never interrupt homing or motor cleanup.

    def _wait_home(self, control, *, phase="startup"):
        """Close the residual with feedback correction scoped to homing only."""
        with zero_gripper_session(self.robot) as servo:
            return self._settle_home(control, servo, phase=phase)

    def _settle_home(self, control, servo, *, phase="startup"):
        """Confirm measured arrival, not just completion of the zero trajectory.

        Native safe_zero only guarantees the six-arm trajectory; its conditional
        170-degree gripper target is not a gripper zero. Both entry and exit must
        explicitly close the gripper and verify all seven measured positions.
        No motor zero register or LeRobot calibration file is changed.
        """
        deadline = time.monotonic() + min(self.shutdown_cfg.home_timeout_s, MAX_REFINEMENT_S)
        precision = max(min(control.settle_gripper_deg, ZERO_PRECISION_DEG), GRIPPER_TOLERANCE_DEG)
        stable_since = None
        while True:
            _check_cooperative_deadline()
            measured, _ = self._home_feedback(refresh=True)
            now = time.monotonic()
            arm_error = float(np.max(np.abs(measured[:6])))
            gripper_error = float(abs(measured[6]))
            arrival = servo.observe(float(measured[6]), now, precision)
            self._last_zero_refinement = dict(
                precision_deg=precision, arrival=arrival, torque=dict(servo.last))
            if (
                arm_error <= self.shutdown_cfg.arm_tolerance_deg
                and gripper_error <= precision
                and arrival["stationary"]
            ):
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= self.shutdown_cfg.settle_s:
                    self._event("zero_refinement_complete", phase=phase,
                                measured_physical_deg=measured.tolist(),
                                **self._last_zero_refinement)
                    return measured.tolist()
            else:
                stable_since = None
            if arrival["stalled"]:
                reason = (
                    f"{phase.capitalize()} gripper zero stalled at {measured[6]:.3f}deg; "
                    f"target=0deg, no measurable progress for {arrival['no_progress_s']:.2f}s"
                )
                self.inhibit_home(reason)
                raise HardwareError(reason)
            if now >= deadline:
                reason = (
                    f"{phase.capitalize()} zero not reached: arm={arm_error:.3f}deg, "
                    f"gripper={gripper_error:.3f}deg"
                )
                self.inhibit_home(reason)
                raise HardwareError(reason)
            self._send(np.zeros(7))
            time.sleep(1 / 30)

    def _native_home(self):
        """Check the full forward sweep, then preserve the native finish."""
        from .front_home import plan_home, execute_home
        codec = getattr(self, '_home_geometry', None)
        if codec is None:
            self._home_geometry = codec = B601HomeGeometry()
        if not np.array_equal(self.directions, codec.scale):
            raise HardwareError('Driver direction/scale differs from the audited B601 home geometry')
        measured, _ = self._home_feedback(refresh=True)
        path = plan_home(codec, measured, self.limits)
        self._event('home_forward_plan', phase=(self._home_progress_state or {}).get('phase'),
                    **path.summary())
        if not path.native:
            with homing_deadline(self.shutdown_cfg.home_timeout_s):
                execute_home(self, codec, path)
            if self._home_progress_state is not None:
                self._home_progress_state.update(stage='native_arm', emitted=None)
        return self._native_arm_home()

    def _native_arm_home(self):
        """Run native two-stage arm homing, then verify fresh measured arrival.

        No shell reset process is started: this session retains the shared robot locks
        and CAN connection. _home subsequently closes and verifies the gripper.
        """
        completed = []
        errors = []
        event = self._event

        class Observer(logging.Handler):
            def emit(self, record):
                message = record.getMessage()
                event("driver_home", level=record.levelname, message=message)
                if message == "safe_zero done.":
                    completed.append(True)
                if record.levelno >= logging.ERROR:
                    errors.append(message)

        logger = logging.getLogger("lerobot_robot_seeed_b601.seeed_b601_follower")
        handler, old_level = Observer(), logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            with homing_deadline(self.shutdown_cfg.home_timeout_s):
                self._home_feedback(refresh=True)
                self._home_active = True
                self.robot.safe_zero(exit_on_complete=False)
                if not completed or errors:
                    raise HardwareError(f"Native home did not complete: {errors}")
                stable_since = None
                while True:
                    _check_cooperative_deadline()
                    measured, _ = self.feedback.refresh()
                    self._home_feedback()
                    now = time.monotonic()
                    if np.max(np.abs(measured[:6])) <= self.shutdown_cfg.arm_tolerance_deg:
                        if stable_since is None:
                            stable_since = now
                        if now - stable_since >= self.shutdown_cfg.settle_s:
                            return measured.tolist()
                    else:
                        stable_since = None
                    time.sleep(0.02)
        except BaseException as exc:
            self.inhibit_home(f"Native home failed: {exc}")
            raise
        finally:
            self._home_active = False
            logger.removeHandler(handler)
            logger.setLevel(old_level)

