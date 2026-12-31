"""Return to the calibrated zero using the B601-RS forward-checked homing sequence."""
import logging
import time
import numpy as np
from .native_homing import NativeHome
from .zero_servo import ZERO_PRECISION_DEG
from .front_home import FORWARD_LIMIT_M, CLEARANCE_M, MAX_SPEED_DEG_S, MAX_ACCEL_DEG_S2


def home_before_policy(robot, monitor, event, result, *, gripper_speed_deg_s=60., publish=None, phase='startup', preserve_gripper=False):
    logging.getLogger(NativeHome.__module__).setLevel(logging.INFO)
    home = NativeHome(robot, monitor, event, gripper_speed_deg_s=gripper_speed_deg_s, publish=publish)
    result.update(requested=True, method='forward_checked_home_then_native_finish',
                  home_forward_limit_m=FORWARD_LIMIT_M, home_forward_clearance_m=CLEARANCE_M,
                  home_max_speed_deg_s=MAX_SPEED_DEG_S, home_max_accel_deg_s2=MAX_ACCEL_DEG_S2,
                  home_phase_timeout_s=home.shutdown_cfg.home_timeout_s,
                  calibration_written=False, driver_completed=False, ok=False,
                  gripper_target_physical_deg=0., gripper_speed_deg_s=gripper_speed_deg_s,
                  arm_tolerance_deg=home.shutdown_cfg.arm_tolerance_deg,
                  gripper_tolerance_deg=max(min(home.control.settle_gripper_deg, ZERO_PRECISION_DEG), 3.0),
                  messages=[], errors=[])
    result.pop('reason', None)
    def record(kind, **fields):
        if kind == 'driver_home':
            result['messages'].append(fields.copy())
            if fields.get('message') == 'safe_zero done.':
                result['driver_completed'] = True
            if fields.get('level') in ('ERROR', 'CRITICAL'):
                result['errors'].append(fields['message'])
        event(kind, **fields)
    home.event = record
    native = home._native_home
    def arm_home():
        measured = native()
        result['after_arm_home_physical'] = measured
        return measured
    home._native_home = arm_home
    started = time.monotonic()
    try:
        robot._b601_home_phase = phase
        measured = home._home(home.control, phase=phase, preserve_gripper=preserve_gripper)
        result.update(after_physical=measured, ok=True, zero_verified=(not preserve_gripper),
                      completed_monotonic=time.monotonic())
        result['zero_refinement'] = home._last_zero_refinement
        return np.asarray(measured, dtype=float)
    except BaseException as exc:
        home.inhibit_home(f'{phase} native homing failed: {exc}')
        result['errors'].append(f'{type(exc).__name__}: {exc}')
        result['zero_refinement'] = home._last_zero_refinement
        if hasattr(exc, 'homing_context'):
            result['homing_diagnostic'] = exc.homing_context
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
