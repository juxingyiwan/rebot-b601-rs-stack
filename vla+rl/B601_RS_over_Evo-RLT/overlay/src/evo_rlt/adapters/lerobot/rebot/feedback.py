"""Receive timestamps independent of MotorBridge's untimestamped state cache."""
import math
from collections import deque
import threading
import time

import numpy as np
from .joints import JOINTS
from .zero_servo import corrected_gripper_torque


from .driver_limits import load as _driver_limits
TEMPERATURE_LIMIT_C = _driver_limits()['temperature_limit_c']
RAW_FRAME_LIMIT = 512
UNSIGNED_INT16_NEG_MIN_C = 3276.8
UNSIGNED_INT16_MAX_C = 6553.6


class MotorFeedbackError(RuntimeError):
    """A latched motor/feedback fault, distinct from an operator interrupt."""


class StaleFeedback(MotorFeedbackError):
    """Timing fault; policy stays stopped even if shutdown feedback recovers."""


def _is_sentinel_temp(value):
    return UNSIGNED_INT16_NEG_MIN_C <= value <= UNSIGNED_INT16_MAX_C


def filter_temperatures(temperatures):
    """Separate RobStride uint16 negative-temperature wraparound sentinels (e.g., 6533.6 C = -20 C) from valid reads.

    Persistent negative-sentinel readings are isolated per frame as compat glitches so valid motors
    continue to be checked against TEMPERATURE_LIMIT_C, while an all-sentinel frame still fails closed.
    """
    valid = {}
    glitches = {}
    for name, raw in temperatures.items():
        value = float(raw)
        if not math.isfinite(value):
            raise MotorFeedbackError(f'{name}: non-finite motor temperature {value}°C')
        if _is_sentinel_temp(value):
            glitches[name] = value
        elif value < -30.0:
            raise MotorFeedbackError(f'{name}: implausible cold motor temperature {value}°C')
        else:
            valid[name] = value
    if glitches and not valid:
        raise MotorFeedbackError(f'All motor temperature readings hit RobStride sentinel range: {glitches}')
    return valid, glitches


def check_temperatures(temperatures):
    """Keep the existing limit; invalid readings must not bypass protection."""
    valid, _glitches = filter_temperatures(temperatures)
    for name, value in valid.items():
        if value >= TEMPERATURE_LIMIT_C:
            raise MotorFeedbackError(f'{name}: motor temperature {value}°C')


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


class MotorTemperatureGuard:
    """Local follower mixin; do not patch the shared LeRobot installation.

    The native driver raises KeyboardInterrupt for overheat. Check the same
    temperature sample before it reaches that branch, including during homing.
    """

    def mit_output_torque_limit(self, motor, pos_target):
        native = super().mit_output_torque_limit(motor, pos_target)
        return corrected_gripper_torque(self, motor, pos_target, native)

    def _read_motor_temperatures(self):
        reason = motor_fault_reason(self)
        if reason:
            raise MotorFeedbackError(reason)
        temperatures = super()._read_motor_temperatures()
        try:
            check_temperatures(temperatures)
        except MotorFeedbackError as exc:
            self._motor_fault_reason = str(exc)
            monitor = getattr(self, '_feedback_monitor', None)
            if monitor is not None:
                monitor.record_fault(str(exc), native_temperatures=temperatures)
            raise
        return temperatures

    def send_action(self, action):
        # Native send_action skips its temperature read inside safe_zero. Still
        # reject targets if a fault has already been latched by either reader.
        reason = motor_fault_reason(self)
        if reason:
            raise MotorFeedbackError(reason)
        if getattr(self, '_b601_home_active', False):
            monitor = getattr(self, '_feedback_monitor', None)
            if monitor is None:
                raise MotorFeedbackError('No feedback monitor available for native homing')
            monitor.refresh_disabled()
        return super().send_action(action)

    def safe_zero(self, *args, **kwargs):
        if getattr(self, '_emergency_disable_requested', False):
            raise MotorFeedbackError('Driver requested emergency disable; safe_zero inhibited')
        reason = motor_fault_reason(self)
        if reason:
            raise MotorFeedbackError(reason)
        return super().safe_zero(*args, **kwargs)


def _json_scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def enable_motor_with_diagnostics(robot, name):
    """Keep the driver's enable checks; only add feedback to its error."""
    motor = robot.motors[name]
    try:
        motor.enable()
    except Exception as exc:
        try:
            degrees = math.degrees(motor.robstride_get_param_f32(0x7019, 80))
            if not math.isfinite(degrees):
                raise ValueError('non-finite register feedback')
            detail = f'current_physical_deg={degrees:.3f} (register 0x7019)'
        except Exception as read_error:
            detail = f'current_physical_deg=unavailable ({type(read_error).__name__}: {read_error})'
        raise RuntimeError(f'{name} enable failed: {exc}; {detail}') from exc


def describe_state(name, state):
    if state is None:
        return f'{name}: current_physical_deg=unavailable (missing feedback)'
    return (f'{name}: current_physical_deg={math.degrees(state.pos):.3f}, '
            f'status_code={state.status_code}, temperature_c={state.t_mos:.1f}')


class FeedbackMonitor:
    def __init__(self, robot, event=None):
        import can
        from .channel import socketcan_channel
        self.robot = robot
        self.bus = can.Bus(channel=socketcan_channel(robot.config), interface="socketcan", receive_own_messages=False)
        self.latest = {}
        self.error = None
        self.permanent_error = None
        self.fault_kind = None
        self.shutdown_only = False
        self._shutdown_home_authorized = False
        self.event = event
        self.raw_frames = deque(maxlen=RAW_FRAME_LIMIT)
        self.last_states = ()
        self.fault_recorded = False
        self.stop = threading.Event()
        self.lock = threading.Lock()
        robot._feedback_monitor = self
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                msg = self.bus.recv(timeout=.02)
                if msg is None:
                    continue
                self._receive(msg)
        except Exception as exc:
            with self.lock:
                self.error = self.error or str(exc)
                self.permanent_error = str(exc)

    def _receive(self, msg):
        with self.lock:
            if msg.is_rx or msg.is_error_frame:
                self.raw_frames.append(dict(timestamp=msg.timestamp,
                    arbitration_id=msg.arbitration_id, is_extended_id=msg.is_extended_id,
                    is_error_frame=msg.is_error_frame, dlc=msg.dlc, data_hex=bytes(msg.data).hex()))
            if msg.is_error_frame:
                self.error = self.error or 'CAN error frame'
                self.permanent_error = 'CAN error frame'
            if (msg.is_rx and not msg.is_error_frame and msg.is_extended_id
                    and not msg.is_remote_frame and (msg.arbitration_id & 255) == 0xFD
                    and ((msg.arbitration_id >> 24) & 31) == 2
                    and msg.dlc == 8 and len(msg.data) == 8
                    and not bytes(msg.data).startswith(bytes.fromhex('00c456'))):
                motor_id = (msg.arbitration_id >> 8) & 255
                if motor_id not in range(1, 8):
                    return
                # SocketCAN timestamp measures arrival, even if Python was delayed.
                self.latest[motor_id] = (msg.timestamp, (msg.arbitration_id >> 16) & 63)
                if motor_id in range(1, 8) and self.latest[motor_id][1]:
                    self.permanent_error = f'Motor {motor_id} fault flags: {self.latest[motor_id][1]}'
                    self.error = self.error or self.permanent_error

    def record_fault(self, reason, *, native_temperatures=None, kind='permanent'):
        """Latch first, then capture diagnostics once without masking cleanup."""
        with self.lock:
            self.error = self.error or reason
            if kind != 'stale':self.permanent_error = reason
            if getattr(self, 'fault_kind', None) != 'permanent':self.fault_kind = kind
            self.robot._motor_fault_reason = self.error
            if self.fault_recorded:
                return
            self.fault_recorded = True
            frames = list(self.raw_frames)
            states = self.last_states
        if self.event is None:
            return
        try:
            fields = ('arbitration_id', 'status_code', 'pos', 'vel', 'torq', 't_mos', 't_rotor')
            self.event('motor_feedback_fault', reason=self.error,
                temperature_limit_c=TEMPERATURE_LIMIT_C,
                last_snapshot_states={name: None if state is None else {
                    key: _json_scalar(getattr(state, key, None)) for key in fields}
                    for name, state in zip(JOINTS, states)},
                native_temperatures_c={key: _json_scalar(value)
                    for key, value in (native_temperatures or {}).items()},
                recent_can_frames=frames)
        except Exception:
            # A full disk or failed diagnostic sink cannot clear the fault or
            # prevent the caller from disabling motors.
            pass

    def snapshot(self):
        try:
            return self._snapshot()
        except Exception as exc:
            self.record_fault(str(exc), kind='stale' if isinstance(exc, StaleFeedback) else 'permanent')
            if isinstance(exc, StaleFeedback):raise
            raise MotorFeedbackError(str(exc)) from exc

    def _snapshot(self, *, recovering=False):
        if getattr(self, 'permanent_error', None):raise MotorFeedbackError(self.permanent_error)
        if self.error and not (getattr(self, 'fault_kind', None) == 'stale' and
                (recovering or getattr(self, '_shutdown_home_authorized', False))):
            if getattr(self, 'fault_kind', None) == 'stale':raise StaleFeedback(self.error)
            raise MotorFeedbackError(self.error)
        with self.lock:
            received = dict(self.latest)
        now = time.time()
        ages = [now-received.get(i, (-1e9, 0))[0] for i in range(1,8)]
        if max(ages) > 1.5 or min(ages) < -.5:
            raise StaleFeedback(f"Stale CAN feedback: {ages}")
        self.robot.bus.poll_feedback_once()
        if max(time.time()-received[i][0] for i in range(1,8)) > 1.5:
            raise StaleFeedback('CAN feedback expired while reading driver state')
        states = [self.robot.motors[name].get_state() for name in JOINTS]
        with self.lock:
            self.last_states = tuple(states)
        raw_temps = {name: state.t_mos for name, state in zip(JOINTS, states) if state is not None}
        valid_temps, glitch_temps = filter_temperatures(raw_temps)
        faults = [f'{describe_state(name, state)}, fault_flags={received[i+1][1]}'
                  for i, (name, state) in enumerate(zip(JOINTS, states))
                  if received[i+1][1] or state is None or state.status_code != 0
                  or not math.isfinite(state.t_mos)
                  or (name not in glitch_temps and (state.t_mos < -30.0 or state.t_mos >= TEMPERATURE_LIMIT_C))]
        if faults:
            raise RuntimeError('Invalid motor state, fault, or excessive temperature: '+'; '.join(faults))
        position = np.array([math.degrees(s.pos) for s in states], dtype=np.float32)
        if not np.isfinite(position).all():
            raise RuntimeError("Non-finite motor feedback")
        return position, dict(feedback_age_max=max(ages), temperature_max=max(valid_temps.values()),
                              motor_temperature_c=raw_temps,
                              temperature_glitches_c=glitch_temps)

    def refresh_disabled(self):
        """Obtain fresh status ACKs while the disabled motor is not streaming.

        The deployed firmware replies to ACTIVE_REPORT but does not continuously
        stream while disabled. This requests reports only; it does not enable,
        command a target, clear faults, or change the zero calibration.
        """
        reason = motor_fault_reason(self.robot, self)
        if reason:raise MotorFeedbackError(reason)
        started = time.time()
        for motor in self.robot.motors.values():
            motor.robstride_set_active_report(True)
        deadline = time.monotonic()+.5
        while time.monotonic() < deadline:
            with self.lock:
                fresh = all(self.latest.get(i, (-1,0))[0] >= started for i in range(1,8))
            if fresh:
                return self.snapshot()
            time.sleep(.002)
        reason = 'Missing fresh disabled-motor status responses'
        self.record_fault(reason)
        raise MotorFeedbackError(reason)

    def recover_for_shutdown(self, *, timeout_s=1., settle_s=.25, hold=None):
        """Fresh reports authorize ONLY final homing, never policy resumption.

        Preserve the original fault and require healthy feedback for a contiguous
        interval. No enable, fault reset, calibration or inferred type-24 status.
        Caller wraps this in the native homing deadline to bound SDK calls too.
        """
        self.shutdown_only = True
        self._shutdown_home_authorized = False
        if getattr(self, 'fault_kind', None) != 'stale' or getattr(self, 'permanent_error', None):
            raise MotorFeedbackError(motor_fault_reason(self.robot, self) or 'Not a recoverable stale-feedback fault')
        deadline=time.monotonic()+timeout_s;healthy_since=None;last=None
        while time.monotonic()<deadline:
            requested=time.time()
            for motor in self.robot.motors.values():motor.robstride_set_active_report(True)
            response_deadline=min(deadline,time.monotonic()+.1);fresh=False
            while time.monotonic()<response_deadline:
                with self.lock:
                    fresh=all(self.latest.get(i,(-1,0))[0]>=requested for i in range(1,8))
                if fresh:break
                time.sleep(.002)
            try:
                if not fresh:raise StaleFeedback('Missing new shutdown status responses')
                last=self._snapshot(recovering=True)
                if healthy_since is None:healthy_since=time.monotonic()
                self._shutdown_home_authorized=True
                try:
                    if hold is not None:hold(last[0])
                finally:self._shutdown_home_authorized=False
                if time.monotonic()-healthy_since>=settle_s:
                    self._shutdown_home_authorized=True
                    return last
            except StaleFeedback:
                healthy_since=None
            except Exception as exc:
                self.record_fault(str(exc));raise MotorFeedbackError(str(exc)) from exc
            time.sleep(.01)
        raise StaleFeedback('Shutdown feedback recovery timed out; disable only')

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        self.bus.shutdown()
