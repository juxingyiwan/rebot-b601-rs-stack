"""Central B601 exit path: home, verify, release; healthy failures stay held."""
from __future__ import annotations
import logging
import math
import threading
import time
from .signals import protect_cleanup


class HomingFailed(RuntimeError):
    pass


class CommandRejected(RuntimeError):
    pass


class ThermalReturnRequired(CommandRejected):
    """Healthy thermal return request, distinct from a driver/motor fault."""


def probe_scope(robot):
    scopes = [getattr(robot, name, None) for name in
              ('_position_probe', '_compensation_probe', '_supported_teleop','_handoff_probe','_policy_trial')]
    scopes = [scope for scope in scopes if scope is not None]
    if len(scopes) > 1:
        raise CommandRejected('Only one restricted commissioning scope may own an arm')
    return scopes[0] if scopes else None


class HomingLifecycle:
    def __init__(self, robot, event, *, monitor_factory=None, home=None):
        if monitor_factory is None:
            from .feedback import FeedbackMonitor
            monitor_factory = FeedbackMonitor
        if home is None:
            from .startup_home import home_before_policy
            home = home_before_policy
        self.robot, self.event = robot, event
        self.monitor_factory, self.home_impl = monitor_factory, home
        self.ready = self.closed = self.closing = False
        self.failure = None
        self.cleanup_errors = []
        self.monitor = None
        self.lock = threading.RLock()
        self.owner = threading.get_ident()
        self.policy_blocked = False
        self.generation = 0
        self.release_authorized = self.enable_authorized = False
        self.enabled = []
        self.lease = None
        self.owned_journal = None
        self.hold_target = None

    def emit(self, kind, **fields):
        try:
            self.event(kind, **fields)
        except BaseException:
            # Diagnostics are not allowed to turn a safe hold into torque-off.
            pass

    def block_policy(self):
        self.policy_blocked = True
        self.generation += 1

    def send(self, operation, action):
        generation = self.generation
        with self.lock:
            internal = threading.get_ident() == self.owner and getattr(self.robot, '_sft_homing', False)
            maintenance_startup = (threading.get_ident() == self.owner and self.enable_authorized)
            if getattr(self.robot, '_maintenance_home_only', False) and not (internal or maintenance_startup):
                raise CommandRejected('Maintenance scope permits native startup/home/cleanup only')
            if self.closed or (not internal and (self.policy_blocked or generation != self.generation)):
                raise CommandRejected('Policy action rejected during/after B601 reset or shutdown')
            probe = probe_scope(self.robot)
            if probe is not None and not (internal or maintenance_startup):
                if not self.ready or self.failure or threading.get_ident() != self.owner:
                    raise CommandRejected('Position probe requires the healthy motor owner')
                if action is not None:
                    with probe.command(action):
                        return operation(action)
                if probe.current is None:
                    raise CommandRejected('Raw send outside a checked position probe action')
            return operation(action)

    def feedback(self):
        if self.monitor is None:
            self.monitor = self.monitor_factory(self.robot, event=self.emit)
        return self.monitor

    def _prepare_home(self):
        from .feedback import StaleFeedback, MotorFeedbackError
        from .native_homing import homing_deadline
        monitor = self.feedback()
        if getattr(self.robot, '_emergency_disable_requested', False):
            raise MotorFeedbackError('Driver emergency disable is active; holding is prohibited')
        with homing_deadline(1.2):
            try:
                if getattr(monitor, 'fault_kind', None) == 'stale':
                    raise StaleFeedback(str(monitor.error))
                monitor.refresh_disabled()
            except StaleFeedback as exc:
                self.emit('shutdown_feedback_recovery_started', reason=str(exc))
                monitor.recover_for_shutdown(timeout_s=1., settle_s=.25)
                self.emit('shutdown_feedback_recovered', policy_resumed=False)

    def home(self, reason):
        if threading.get_ident() != self.owner:
            raise HomingFailed('Only the motor owner thread may run bounded homing')
        if self.closed or not self.ready or self.failure:
            raise HomingFailed(self.failure or 'Robot not fully enabled; homing unavailable')
        self.block_policy()
        with self.lock, protect_cleanup():
            self.emit('home_requested', reason=reason)
            result = {}
            previous_disable = logging.root.manager.disable
            logging.disable(logging.NOTSET)
            self.robot._sft_homing = True
            try:
                self._prepare_home()
                self.home_impl(self.robot, self.monitor, self.emit, result, phase=reason)
                if not result.get('ok') or not result.get('zero_verified'):
                    raise HomingFailed('Homing returned without measured zero verification')
                self.emit('home_verified', reason=reason, result=result, torque='enabled')
                if not self.closing and not getattr(self.monitor, 'shutdown_only', False):
                    self.policy_blocked = False
                return True
            except BaseException as exc:
                self.failure = f'{type(exc).__name__}: {exc}'
                self.robot._native_home_inhibited = self.failure
                self.emit('home_failed', reason=reason, error=self.failure, result=result)
                raise HomingFailed(self.failure) from exc
            finally:
                self.robot._sft_homing = False
                self.robot._b601_home_active = False
                logging.disable(previous_disable)

    def _hold_after_failed_home(self):
        """Retain control after a healthy homing error, never retry motion blindly.

        Fresh healthy feedback authorizes a measured-pose hold. An ensuing
        motor/temperature/CAN fault ends holding and requests emergency release.
        Ordinary software signals cannot convert this state into a gravity drop.
        """
        import numpy as np
        from .feedback import MotorFeedbackError
        from .joints import JOINTS
        from .native_homing import homing_deadline
        self.emit('fault_hold_requested', reason=self.failure)
        monitor = self.feedback()
        if getattr(self.robot, '_emergency_disable_requested', False):
            raise MotorFeedbackError('Driver emergency disable is active; holding is prohibited')
        self.robot._sft_homing = True
        try:
            with homing_deadline(1.2):
                measured, _ = monitor.refresh_disabled()
                if self.hold_target is None:
                    self.hold_target = np.asarray(measured, dtype=float).copy()
                target = self.hold_target
                action = measured_hold_action(self.robot, target)
                self.robot.send_action(action)
            self.emit('fault_holding', measured=target.tolist(), policy_resumed=False,
                      message='Homing failed: torque retained; software exit blocked. On-site intervention required.')
            last_report = time.monotonic()
            excursion_reported = False
            while True:
                with homing_deadline(1.2):
                    measured, status = monitor.refresh_disabled()
                    # Validate finite feedback and the original physical limits
                    # without changing the latched target or commanding motion.
                    measured_hold_action(self.robot, measured)
                    if np.max(np.abs(np.asarray(measured)-target)) > 2.:
                        if not excursion_reported:
                            self.emit('fault_hold_excursion', measured=list(measured),
                                      target=target.tolist(), tolerance_deg=2.,
                                      message='Tracking failed; retaining monitored hold for on-site intervention')
                            excursion_reported = True
                    self.robot.send_action(action)
                if time.monotonic()-last_report >= 5:
                    self.emit('fault_holding', measured=list(measured), **status)
                    last_report = time.monotonic()
                time.sleep(.05)
        finally:
            self.robot._sft_homing = False

    def disconnect(self):
        if self.closed:
            return
        if threading.get_ident() != self.owner:
            self.block_policy()
            raise HomingFailed('Background thread cannot release B601; owner cleanup is required')
        self.closing = True
        self.block_policy()
        robot, home_error = self.robot, None
        with self.lock, protect_cleanup():
            try:
                if robot.bus is not None and self.ready:
                    try:
                        self.home('shutdown')
                    except BaseException:
                        from .feedback import MotorFeedbackError
                        from .native_homing import HomingTimeout
                        while True:
                            try:
                                self._hold_after_failed_home()
                            except (MotorFeedbackError, HomingTimeout):
                                raise
                            except BaseException as exc:
                                # A Python/logging/shape error is not evidence
                                # that cutting torque is safe. Preserve ownership.
                                self.emit('software_fault_exit_blocked', error=str(exc))
                            time.sleep(.1)
                elif robot.bus is None and self.enabled:
                    raise HomingFailed('Motor connection unavailable; home/disable cannot be confirmed')
                elif robot.bus is not None and self.enabled:
                    raise HomingFailed('Only part of the arm enabled; coordinated homing unavailable')
            except BaseException as exc:
                home_error = exc
                self.emit('emergency_release', error=str(exc), zero_verified=False,
                          home_failure=self.failure, enabled=list(self.enabled))
            finally:
                errors = self.cleanup_errors
                def attempt(label, operation):
                    try:
                        operation()
                    except BaseException as exc:
                        errors.append(f'{label}: {type(exc).__name__}: {exc}')
                self.release_authorized = True
                try:
                    if robot.bus is not None:
                        self.emit('disable_started', zero_verified=home_error is None and self.ready)
                        for name in reversed(self.enabled):
                            attempt('disable '+name, robot.motors[name].disable)
                        if self.monitor is not None:
                            attempt('feedback monitor', self.monitor.close)
                        bus = robot.bus
                        attempt('close_bus', bus.close_bus)
                        for name, motor in robot.motors.items():
                            attempt('close '+name, motor.close)
                        attempt('bus.close', bus.close)
                        robot.bus = None
                    for name, camera in robot.cameras.items():
                        if camera.is_connected:
                            attempt('camera '+name, camera.disconnect)
                    self.closed = True
                    self.emit('disconnected', ok=home_error is None and not errors, errors=errors)
                finally:
                    self.release_authorized = False
                    if self.lease is not None:
                        self.lease.__exit__(None, None, None)
                        self.lease = None
                    if self.owned_journal is not None:
                        try:
                            self.owned_journal.close()
                        except Exception:
                            pass
        if home_error is not None:
            raise HomingFailed(f'Unsafe motor state prevented home/hold: {home_error}') from home_error
        if self.cleanup_errors:
            raise HomingFailed('Hardware cleanup failed: '+ '; '.join(self.cleanup_errors))


class ReleaseGuard:
    """Exposed motor/bus release methods enter the same owner cleanup."""
    def __init__(self, inner, lifecycle, motor_name=None):
        self._inner, self._lifecycle = inner, lifecycle
        self._motor_name = motor_name

    def __getattr__(self, name):
        operation = getattr(self._inner, name)
        probe = probe_scope(self._lifecycle.robot)
        internal = (threading.get_ident() == self._lifecycle.owner and (
            getattr(self._lifecycle.robot, '_sft_homing', False) or self._lifecycle.enable_authorized))
        if (probe is not None and not internal and
                (name.startswith(('set_', 'robstride_set_')) and name != 'robstride_set_active_report')):
            raise CommandRejected('Parameter writes are forbidden in a position probe')
        if name in ('disable', 'disable_all', 'close', 'close_bus'):
            def release(*args, **kwargs):
                if self._lifecycle.release_authorized:
                    return operation(*args, **kwargs)
                self._lifecycle.emit('release_intercepted', method=name)
                return self._lifecycle.disconnect()
            return release
        if name == 'clear_error':
            def reject_fault_reset(*args, **kwargs):
                raise CommandRejected('Fault clearing is restricted to verified disabled-startup preflight')
            return reject_fault_reset
        if name in ('enable', 'enable_all', 'ensure_mode'):
            def enable(*args, **kwargs):
                if not self._lifecycle.enable_authorized or self._lifecycle.closing:
                    raise CommandRejected('Motor enable/mode/fault reset outside managed startup is forbidden')
                return operation(*args, **kwargs)
            return enable
        if name.startswith(('send_', 'set_zero', 'robstride_set_zero')):
            if 'zero' in name:
                def reject(*args, **kwargs):
                    raise CommandRejected('Changing calibrated motor zero during a session is forbidden')
                return reject
            def send(*args, **kwargs):
                probe = probe_scope(self._lifecycle.robot)
                internal = (threading.get_ident() == self._lifecycle.owner and (
                    getattr(self._lifecycle.robot, '_sft_homing', False) or self._lifecycle.enable_authorized))
                policy=getattr(self._lifecycle.robot,'_driver_limit_policy',None)
                if name=='send_mit' and policy is not None and self._motor_name is not None:
                    from .driver_limits import validate_mit
                    validate_mit(policy,self._motor_name,self._inner,args,kwargs)
                if probe is not None and not internal:
                    probe.motor_command(self._motor_name, name, args, kwargs)
                return self._lifecycle.send(lambda _: operation(*args, **kwargs), None)
            return send
        return operation


def measured_hold_action(robot, measured):
    """Invert native scaling without allowing a generally clipped hold target."""
    import numpy as np
    from .joints import JOINTS
    from .feedback import MotorFeedbackError
    from .home_geometry import B601HomeGeometry
    target = np.asarray(measured, dtype=float)
    directions = np.asarray([robot.config.joint_directions[j] for j in JOINTS], dtype=float)
    limits = np.asarray([robot.config.joint_limits[j] for j in JOINTS], dtype=float)
    if not np.array_equal(directions, B601HomeGeometry().scale):
        raise HomingFailed('Unrecognized B601 direction/scale configuration')
    if (target.shape != (7,) or not np.isfinite(target).all() or limits.shape != (7,2)
            or not np.isfinite(limits).all()):
        raise MotorFeedbackError('Invalid measured pose or driver limits; holding refused')
    # Exact zero lies between two status codes.  Normalize only that known
    # half-step representation; larger excursions remain hard failures.
    from .driver_limits import normalize_measured_boundary
    target = normalize_measured_boundary(target, limits)
    outside = np.flatnonzero((target < limits[:,0]) | (target > limits[:,1]))
    if len(outside):
        detail = '; '.join(f'{JOINTS[i]}={target[i]:.3f}deg outside '
                          f'[{limits[i,0]:.3f}, {limits[i,1]:.3f}]deg' for i in outside)
        raise MotorFeedbackError('Measured pose cannot be held within driver limits: '+detail+
                                 '; refusing automatic clipping or zero-calibration changes')
    return dict(zip((j+'.pos' for j in JOINTS), (target/directions).tolist()))


def check_existing_zero(measured):
    """Verify the existing home tolerances without issuing a motor command."""
    import numpy as np
    from .native_homing import ARM_TOLERANCE_DEG
    from .zero_servo import ZERO_PRECISION_DEG
    q=np.asarray(measured,dtype=float)
    if (q.shape!=(7,) or not np.isfinite(q).all() or np.any(np.abs(q[:6])>ARM_TOLERANCE_DEG)
            or abs(q[6])>ZERO_PRECISION_DEG):
        raise CommandRejected('Current measured pose is not verified zero; direct entry rejected')
    return q


def accept_verified_startup_zero(life, reason):
    """Observe the unchanged measured-enable hold; do not send a new target."""
    import numpy as np
    from .native_homing import homing_deadline
    with protect_cleanup(), homing_deadline(1.2):
        initial=check_existing_zero(life.feedback().refresh_disabled()[0]).copy()
        until=time.monotonic()+.25
        current=initial
        from .zero_servo import ZERO_PRECISION_DEG
        while time.monotonic()<until:
            current=check_existing_zero(life.feedback().refresh_disabled()[0])
            if np.max(np.abs(current-initial))>ZERO_PRECISION_DEG:
                raise CommandRejected('Current-zero entry is not stationary')
            time.sleep(.02)
    life.emit('startup_zero_accepted',reason=reason,measured=current.tolist(),
        startup_home_skipped=True,calibration_written=False)


def make_follower(config, event=None, *, lock_owned=False, startup_reason='startup', registered_role=None,
                  stop_event=None, operation='runtime', compensation_stage='low', compensation_baseline=None,
                  startup_temperature_limit_c=None, accept_current_zero_once=False):
    if type(accept_current_zero_once) is not bool:
        raise ValueError('accept_current_zero_once must be a boolean')
    if startup_temperature_limit_c is not None and (
            type(startup_temperature_limit_c) not in (int, float)
            or not math.isfinite(float(startup_temperature_limit_c))
            or not 0 < float(startup_temperature_limit_c) <= 75.0):
        raise ValueError('startup_temperature_limit_c must be finite in (0, 75.0]')
    if operation not in ('runtime', 'home', 'position_probe', 'compensation_probe', 'supported_teleop','handoff_probe','recording_trial','policy_trial'):
        raise ValueError('Unsupported managed driver operation')
    if operation=='policy_trial' and registered_role!='follower':
        raise ValueError('A policy trial may only construct the registered follower')
    if operation != 'compensation_probe' and (compensation_stage != 'low' or compensation_baseline is not None):
        raise ValueError('Compensation stage options require the dedicated compensation probe')
    if registered_role is not None:
        from .registered_arm import apply_registered_limits
        apply_registered_limits(config, registered_role)
    from lerobot_robot_seeed_b601 import SeeedB601RSFollower
    from .feedback import MotorTemperatureGuard, enable_motor_with_diagnostics
    from .joints import JOINTS
    owned_journal = event is None
    if owned_journal:
        from .events import Journal
        event = Journal.create()

    class GuardedFollower(MotorTemperatureGuard, SeeedB601RSFollower):
        from .driver_limits import load as _load_limits
        _driver_limit_policy = _load_limits()
        @property
        def is_connected(self):
            if getattr(self, '_sft_homing', False):
                return self.bus is not None and self.sft_home.ready and all(j in self.motors for j in JOINTS)
            return super().is_connected

        def send_action(self, action):
            return self.sft_home.send(super().send_action, action)

        def connect(self, calibrate=True):
            from .access import require_hardware_available, control_locks
            from .native_homing import homing_deadline
            from motorbridge import Controller
            require_hardware_available(operation)
            probe = probe_scope(self)
            if probe is not None:
                probe.validate_config()  # Reject changes before constructing CAN.
            if self.bus is not None or self.sft_home.closed:
                raise RuntimeError('A managed follower may connect only once')
            if not self.calibration:
                raise RuntimeError('Existing calibration is required; this entry never calibrates')
            if self.config.can_adapter != 'socketcan' or (registered_role is None and self.config.port != 'can0'):
                raise RuntimeError('Managed B601 requires socketcan/can0 or an explicitly registered arm')
            life = self.sft_home
            if not lock_owned:
                lease = control_locks(channel=self.config.port)
                lease.__enter__()
                life.lease = lease
            try:
                if registered_role is not None:
                    from .registered_arm import verify_config
                    arm = verify_config(self.config, registered_role, event=life.emit,
                                        cancelled=stop_event.is_set if stop_event is not None else None)
                    life.emit('arm_identity_verified', role=registered_role, interface=arm['interface'],
                              calibration_sha256=arm['calibration_sha256'],
                              joint_limits_deg=self.config.joint_limits)
                if stop_event is not None and stop_event.is_set():
                    raise CommandRejected('Cancelled before motor connection')
                self.bus = Controller(channel=self.config.port)
                self._add_motors_to_bus()
                self.bus = ReleaseGuard(self.bus, life)
                self.motors = {name: ReleaseGuard(motor, life, name) for name,motor in self.motors.items()}
                self._build_gravity_pairing()
                # Measured-hold-before-enable sequence: do not call the
                # native configure()->disable_all() startup shortcut.
                with protect_cleanup(), homing_deadline(8.):
                    from .disabled_startup import prepare_disabled_startup
                    prepare_disabled_startup(life)
                if stop_event is not None and stop_event.is_set():
                    raise CommandRejected('Cancelled before motor enable')
                with protect_cleanup(), homing_deadline(5.):
                    measured, health = life.feedback().refresh_disabled()
                    if accept_current_zero_once:
                        check_existing_zero(measured)
                    if startup_temperature_limit_c is not None:
                        temp_max = float(health['temperature_max'])
                        if not math.isfinite(temp_max) or temp_max >= float(startup_temperature_limit_c):
                            raise CommandRejected(
                                f'Cool all motors below {float(startup_temperature_limit_c):g} C before enabling supported guidance'
                            )
                    for motor in self.motors.values():
                        if motor.robstride_get_param_i8(0x7005, 100) != 0:
                            raise RuntimeError('Expected existing MIT mode; refusing automatic mode switch')
                    probe = probe_scope(self)
                    if probe is not None:
                        probe.check_startup_pose(measured)  # Recheck after leases/identity, BEFORE enable.
                    holding = measured_hold_action(self, measured)
                    life.enable_authorized = True
                    cameras, self.cameras = self.cameras, {}
                    try:
                        self.send_action(holding)
                        for name in JOINTS:
                            life.enabled.append(name)
                            enable_motor_with_diagnostics(self, name)
                            # After the last successful enable the complete arm
                            # can home, even if the following hold send raises.
                            if name == JOINTS[-1]:
                                life.ready = True
                            self.send_action(holding)
                    finally:
                        self.cameras = cameras
                        life.enable_authorized = False
                if accept_current_zero_once:
                    # The normal identity, disabled health, measured enable-hold
                    # and one-connect-only lifecycle above still apply. This
                    # acknowledges measured zero, never fabricates home events.
                    accept_verified_startup_zero(life,startup_reason)
                else:
                    life.home(startup_reason)
                for camera in self.cameras.values():
                    camera.connect()
            except BaseException:
                life.disconnect()
                raise

        def configure(self):
            raise CommandRejected('Reconfiguration would disable motors; use managed startup')

        def calibrate(self):
            raise CommandRejected('Calibration/zero-register changes are forbidden in a policy session')

        def disable_torque(self):
            self.sft_home.emit('release_intercepted', method='disable_torque')
            self.disconnect()

        def disconnect(self):
            self.sft_home.disconnect()

    robot = GuardedFollower(config)
    robot._maintenance_home_only = operation == 'home'
    robot.sft_home = HomingLifecycle(robot, event)
    if operation == 'position_probe':
        from .position_probe import PositionProbeScope
        robot._position_probe = PositionProbeScope(robot, registered_role)
    if operation == 'compensation_probe':
        from .compensation_probe import CompensationProbeScope
        robot._compensation_probe = CompensationProbeScope(robot, registered_role,stage=compensation_stage,baseline=compensation_baseline)
    if operation == 'supported_teleop':
        from .supported_teleop import SupportedTeleopScope
        robot._supported_teleop = SupportedTeleopScope(robot, registered_role)
    if operation=='handoff_probe':
        from .handoff_probe import HandoffScope
        robot._handoff_probe=HandoffScope(robot,registered_role)
    if operation=='recording_trial':
        from .record_trial import RecordingTrialScope
        robot._handoff_probe=RecordingTrialScope(robot,registered_role)
    if operation=='policy_trial':
        from .policy_position import FollowerPolicyScope
        robot._policy_trial=FollowerPolicyScope(robot,registered_role)
    if owned_journal:
        robot.sft_home.owned_journal = event
    return robot
