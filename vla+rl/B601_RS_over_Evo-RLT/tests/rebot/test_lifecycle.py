"""Hardware-free safety regressions for the actual lab SFT rollout interfaces."""
import logging
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS

import pytest

from evo_rlt.adapters.lerobot.rebot.lifecycle import HomingFailed, HomingLifecycle


def fixture_robot(*, fail_home=False, verified=True, camera_connected=True):
    calls = []
    robot = NS(bus=NS(close_bus=lambda: calls.append('close_bus'), close=lambda: calls.append('close')),
               cameras={'front': NS(is_connected=camera_connected, disconnect=lambda: calls.append('camera_close'))},
               motors={'joint': NS(disable=lambda: calls.append('disable'), close=lambda: calls.append('motor_close'))})
    def home(robot, monitor, event, result, *, phase):
        calls.append('home:'+phase)
        if fail_home:
            raise RuntimeError('feedback fault')
        result.update(ok=True, zero_verified=verified)
    from evo_rlt.adapters.lerobot.rebot.feedback import MotorFeedbackError
    def refresh():
        if fail_home or not verified:
            raise MotorFeedbackError('injected permanent motor fault')
        return [0.]*7, {}
    lifecycle = HomingLifecycle(robot, lambda kind, **kw: calls.append(kind), home=home,
                                monitor_factory=lambda *a, **kw: NS(
                                    refresh_disabled=refresh, close=lambda: calls.append('monitor_close')))
    lifecycle.enabled = ['joint']
    lifecycle.ready = True
    robot.sft_home = lifecycle
    robot.disconnect = lifecycle.disconnect
    return robot, calls


def test_reset_homes_and_verifies_without_disable_or_disconnect():
    robot, calls = fixture_robot()
    assert robot.sft_home.home('reset')
    assert 'home:reset' in calls and 'home_verified' in calls
    assert 'disable' not in calls and 'close' not in calls
    assert robot.bus is not None


@pytest.mark.parametrize('camera_connected', [False, True])
def test_shutdown_verifies_before_disable_even_if_camera_is_disconnected(camera_connected):
    robot, calls = fixture_robot(camera_connected=camera_connected)
    robot.disconnect()
    assert calls.index('home:shutdown') < calls.index('home_verified') < calls.index('disable')
    robot.disconnect()
    assert calls.count('home:shutdown') == calls.count('disable') == 1


@pytest.mark.parametrize('fail_home,verified', [(True, True), (False, False)])
def test_failed_or_unverified_home_never_claims_reset_success(fail_home, verified):
    robot, calls = fixture_robot(fail_home=fail_home, verified=verified)
    with pytest.raises(HomingFailed):
        robot.sft_home.home('reset')
    assert 'home_verified' not in calls and 'disable' not in calls
    with pytest.raises(HomingFailed):
        robot.disconnect()
    assert 'emergency_release' in calls
    assert calls.count('home_requested') == 1 and 'home:shutdown' not in calls
    assert calls.index('emergency_release') < calls.index('disable')


def test_native_completion_observer_is_not_muted():
    robot, _ = fixture_robot()
    records = []
    class Observer(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
    logger = logging.getLogger('sft_test_driver')
    handler, old_level, old_disable = Observer(), logger.level, logging.root.manager.disable
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    original = robot.sft_home.home_impl
    def home(*a, **kw):
        logger.info('safe_zero done.')
        original(*a, **kw)
    robot.sft_home.home_impl = home
    try:
        logging.disable(logging.WARNING)
        robot.sft_home.home('reset')
        assert 'safe_zero done.' in records
        assert logging.root.manager.disable == logging.WARNING
    finally:
        logging.disable(old_disable)
        logger.removeHandler(handler)
        logger.setLevel(old_level)


def test_partial_connect_failure_cleans_all_motors_without_blind_home():
    robot, calls = fixture_robot(camera_connected=False)
    robot.sft_home.ready = False
    with pytest.raises(HomingFailed):
        robot.disconnect()
    assert 'home:shutdown' not in calls and 'disable' in calls and robot.bus is None


def test_disable_failure_still_closes_every_resource_and_fails():
    robot, calls = fixture_robot()
    def fail():
        raise RuntimeError('disable ACK missing')
    robot.motors['joint'].disable = fail
    with pytest.raises(HomingFailed, match='cleanup failed'):
        robot.disconnect()
    assert all(k in calls for k in ('close_bus', 'motor_close', 'close', 'camera_close'))


def test_physical_homing_target_uses_inverse_driver_directions():
    import numpy as np
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    from evo_rlt.adapters.lerobot.rebot.native_homing import NativeHome
    scale = np.array([1., 1., -1., -1., -1., 1., 6.])
    sent = []
    def send(action):
        raw = np.array([action[j+'.pos'] for j in JOINTS])
        sent.append(raw)
        return dict(zip((j+'.pos' for j in JOINTS), raw*scale))
    robot = NS(config=NS(joint_directions=dict(zip(JOINTS, scale)),
                        joint_limits={j: (-360.,360.) for j in JOINTS}), send_action=send)
    monitor = NS(snapshot=lambda: (np.zeros(7), {}))
    home = NativeHome(robot, monitor, lambda *a, **kw: None)
    target = np.array([10.,20.,30.,40.,50.,60.,120.])
    home._send(target/scale)
    np.testing.assert_allclose(sent[0], [10.,20.,-30.,-40.,-50.,60.,20.])
    np.testing.assert_allclose(home.last_target, target)


# The following tests import the installed LeRobot classes, but never construct
# a hardware driver, model, camera, CAN controller, or visualization session.


















def test_reused_real_homing_algorithm_requires_driver_completion_and_feedback():
    import numpy as np
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    from evo_rlt.adapters.lerobot.rebot.startup_home import home_before_policy
    from evo_rlt.adapters.lerobot.rebot.home_geometry import B601HomeGeometry
    geometry = B601HomeGeometry()
    calls = []
    robot = NS(config=NS(joint_directions=dict(zip(JOINTS, geometry.scale)),
                        joint_limits=dict(zip(JOINTS, geometry.config['driver_motor_limits_deg']))))
    def safe_zero(*, exit_on_complete):
        assert not exit_on_complete
        calls.append('native_home')
        logging.getLogger('lerobot_robot_seeed_b601.seeed_b601_follower').info('safe_zero done.')
    robot.safe_zero = safe_zero
    robot.send_action = lambda action: {j+'.pos': action[j+'.pos']*d for j,d in zip(JOINTS,geometry.scale)}
    monitor = NS(refresh_disabled=lambda: (np.zeros(7), {}), snapshot=lambda: (np.zeros(7), {}))
    result = {}
    home_before_policy(robot, monitor, lambda *a, **kw: None, result, phase='reset')
    assert result['ok'] and result['zero_verified'] and result['driver_completed']
    assert result['after_physical'] == [0.]*7 and calls == ['native_home']
    assert not hasattr(robot, '_homing_zero_servo')


def test_actual_follower_camera_failure_does_not_block_motor_only_home(tmp_path):
    plugin = pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    config = plugin.SeeedB601RSFollowerConfig(id='offline_test', port='can0', calibration_dir=tmp_path, cameras={})
    robot = make_follower(config, lambda *a, **kw: None)
    assert robot.bus is None  # Driver construction did not open CAN.
    robot.bus = object()
    robot.motors = dict.fromkeys(JOINTS, object())
    robot.cameras = {'broken': NS(is_connected=False)}
    robot.sft_home.ready = True
    assert not robot.is_connected
    robot._sft_homing = True
    assert robot.is_connected
    robot._sft_homing = False
    robot.bus = None  # No disconnect: all above resources were fake.






def test_control_lock_prevents_a_second_session_and_releases_cleanly(monkeypatch, tmp_path):
    from evo_rlt.adapters.lerobot.rebot import access as module
    monkeypatch.setattr(module.Path, 'home', lambda: tmp_path/'fake_user')
    with module.control_locks(tmp_path):
        with pytest.raises(RuntimeError, match='another session'):
            with module.control_locks(tmp_path):
                pytest.fail('second session must not acquire the control lock')
    with module.control_locks(tmp_path):
        pass
