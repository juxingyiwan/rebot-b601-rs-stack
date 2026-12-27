"""Verified B601-RS native homing followed by disable-only SDK cleanup."""
import logging
import time
from feedback import motor_fault_reason, StaleFeedback

DRIVER_LOGGER = 'lerobot_robot_seeed_b601.seeed_b601_follower'

def shutdown_console(message):
    try: print(message, flush=True)
    except (OSError, ValueError): pass

class EpisodeInterrupted(KeyboardInterrupt):
    def __init__(self, signum):
        super().__init__(f'Operator signal {signum}')
        self.signum = signum

def prepare_shutdown_feedback(robot, monitor, event, hold=None):
    """Called after policy cancellation, only with all motors already enabled."""
    from native_homing import homing_deadline
    result=dict(recovered=False,shutdown_only=True)
    if getattr(robot,'_emergency_disable_requested',False):
        result['skipped']='emergency_disable_requested'
        return result
    try:
        # Include a fresh sample: a missed control deadline may precede the
        # first monitor call that would otherwise latch the stale feedback.
        with homing_deadline(1.2):
            try:monitor.snapshot()
            except StaleFeedback:
                event('shutdown_feedback_recovery_started',timeout_s=1.,settle_s=.25)
                monitor.recover_for_shutdown(timeout_s=1.,settle_s=.25,hold=hold)
                result['recovered']=True
                event('shutdown_feedback_recovered',policy_resumed=False)
    except BaseException as exc:
        if hasattr(monitor,'_shutdown_home_authorized'):monitor._shutdown_home_authorized=False
        result['error']=f'{type(exc).__name__}: {exc}'
        logging.getLogger(__name__).warning('Shutdown feedback recovery failed (non-blocking): %s', result['error'])
        event('shutdown_feedback_recovery_failed',reason=result['error'])
    return result

def disconnect_with_reset(robot, event):
    from startup_home import home_before_policy
    fault = motor_fault_reason(robot)
    if fault:
        # Preserve the caller's existing disable-only fault cleanup path.
        return dict(requested=False, reason='motor_feedback_fault', detail=str(fault),
                    driver_completed=False, disconnected=not robot.is_connected,
                    messages=[], errors=[str(fault)], ok=False, zero_verified=False)
    result = dict(requested=True, method='native_safe_zero_then_gripper_close -> disable',
                  driver_completed=False, disconnected=False, messages=[], errors=[], ok=False, zero_verified=False)
    started = time.monotonic()
    try:
        if getattr(robot, '_emergency_disable_requested', False):
            result['errors'].append('Emergency disable requested; homing skipped')
        else:
            monitor = getattr(robot, '_feedback_monitor', None)
            if monitor is None:
                raise RuntimeError('No feedback monitor available for native shutdown homing')
            home_before_policy(robot, monitor, event, result, phase='shutdown')
    except BaseException as exc:
        message = f'{type(exc).__name__}: {exc}'
        if message not in result['errors']: result['errors'].append(message)
    finally:
        # Exactly one homing attempt. The SDK must only disable/close here,
        # including after a timeout, missing monitor or failed arrival check.
        old = getattr(robot, '_skip_safe_zero_on_disconnect', False)
        robot._skip_safe_zero_on_disconnect = True
        class CleanupObserver(logging.Handler):
            def emit(self, record):
                if record.levelno >= logging.ERROR:
                    message=record.getMessage()
                    if record.exc_info: message += f' {record.exc_info[1]}'
                    result['errors'].append(message)
        logger=logging.getLogger(DRIVER_LOGGER)
        handler=CleanupObserver()
        logger.addHandler(handler)
        try:
            robot.disconnect()
        except BaseException as exc:
            result['errors'].append(f'{type(exc).__name__}: {exc}')
        finally:
            logger.removeHandler(handler)
            robot._skip_safe_zero_on_disconnect = old
        result['elapsed_seconds'] = time.monotonic() - started
        result['disconnected'] = not robot.is_connected
    result['ok'] = bool(result['zero_verified'] and result['disconnected'] and not result['errors'])
    return result
