"""Real B601 nominal geometry, dense replay and fake-motor lifecycle tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from native_homing import HardwareError
from home_geometry import B601HomeGeometry
import front_home


LAST_RUN = np.array([1.9117069, 105.2961502, 86.1794205, -62.3822632,
                     18.0180931, 19.3804836, 112.9868317])


@pytest.fixture
def codec():
    return B601HomeGeometry()


def limits(codec):
    return np.asarray(codec.config['driver_motor_limits_deg'], float)


def test_last_run_avoids_595mm_native_sweep_without_joint_or_velocity_jumps(codec):
    plan = front_home.plan_home(codec, LAST_RUN, limits(codec))
    assert not plan.native
    assert 0.594 < plan.native_max_x_m < 0.600  # Includes the inter-sample upper bound.
    u = np.linspace(0, 1, 10001)
    progress = u**3 * (10 + u * (-15 + 6*u))
    q = plan.joints(progress)
    xyz = front_home.tool_positions(codec, q)
    assert np.max(xyz[:, 0]) < 0.366
    assert np.max(xyz[:, 0]) <= plan.planned_max_x_m <= 0.47
    assert np.min(xyz[:, 2]) >= xyz[0, 2] - 1e-9
    assert np.allclose(q[0], LAST_RUN[:6]) and np.array_equal(q[-1], np.zeros(6))
    assert np.all(q >= limits(codec)[:6, 0]) and np.all(q <= limits(codec)[:6, 1])
    dt = plan.duration_s / (len(u)-1)
    velocity = np.diff(q, axis=0) / dt
    acceleration = np.diff(velocity, axis=0) / dt
    assert np.max(abs(velocity)) <= front_home.MAX_SPEED_DEG_S + 1e-6
    assert np.max(abs(acceleration)) <= front_home.MAX_ACCEL_DEG_S2 + 1e-3
    assert np.max(abs(velocity[[0, -1]])) < 0.001


def test_already_home_preserves_native_path_and_gripper_position(codec):
    measured = np.array([.28, -.0879, .13, -.0879, -.04, .77, 200.])
    plan = front_home.plan_home(codec, measured, limits(codec))
    assert plan.native
    assert plan.planned_max_x_m < .31
    assert measured[6] == 200


def test_outside_start_retreats_instead_of_rejecting_homing(codec):
    measured = np.array([0, 105, 86, 0, 0, 0, 100.])
    plan = front_home.plan_home(codec, measured, limits(codec))
    assert plan.start_x_m > .5
    points = front_home.native_path(measured[:6]) if plan.native else plan.joints(np.linspace(0, 1, 10001))
    xyz = front_home.tool_positions(codec, points)
    assert np.max(xyz[:, 0]) <= xyz[0, 0] + 1e-9
    assert xyz[-1, 0] < .47
    assert np.all(np.diff(xyz[:, 0])[xyz[:-1, 0] > .47] <= 1e-8)


@pytest.mark.parametrize('q', [
    [41.8836584, 161.4004051, 160.9427210, -59.3668149, -14.8756184, -55.6944510, 0],
    [-39.6038345, 165.2422165, 142.0805287, 25.6677936, -68.6736037, -30.5507862, 0],
])
def test_coordinated_home_has_no_hidden_forward_peak(codec, q):
    plan = front_home.plan_home(codec, q, limits(codec))
    assert not plan.native
    points = plan.joints(np.linspace(0, 1, 20001))
    x = front_home.tool_positions(codec, points)[:, 0]
    assert max(x) <= max(.47, x[0]) + 1e-7
    assert max(x) <= plan.planned_max_x_m
    if x[0] > .47:
        assert np.all(np.diff(x)[x[:-1] > .47] <= 1e-7)


def test_start_in_clearance_band_can_return_continuously(codec):
    measured = np.array([0., 77, 77, 0, 0, 0, 0])
    plan = front_home.plan_home(codec, measured, limits(codec))
    assert .47 < plan.start_x_m < .5 and plan.native


def test_start_just_inside_clearance_line_is_not_rejected_by_sample_padding(codec):
    angle = np.rad2deg(np.arccos(1 - (.4699 - .30171017) / .236))
    measured = np.array([0., angle, angle, 0, 0, 0, 0])
    plan = front_home.plan_home(codec, measured, limits(codec))
    assert .469 < plan.start_x_m < .47
    assert plan.native and plan.planned_max_x_m <= .5


@pytest.mark.parametrize('bad', ['nan', 'frame', 'unreachable_zero', 'limits'])
def test_invalid_geometry_or_input_fails_before_motion(codec, bad):
    measured = LAST_RUN.copy()
    bounds = limits(codec)
    if bad == 'nan':
        measured[0] = np.nan
    elif bad == 'frame':
        codec.config['base_link'] = 'wrong'
    elif bad == 'limits':
        bounds[0] = [1, 100]
    else:
        codec.fk.chain[0][0][0, 3] += 2
    if bad == 'unreachable_zero':
        assert front_home.plan_home(codec, measured, bounds).native
    else:
        with pytest.raises(HardwareError):
            front_home.plan_home(codec, measured, bounds)




def make_home_robot(codec, monkeypatch):
    import native_homing
    import startup_home
    import shutdown
    import lerobot_robot_seeed_b601.seeed_b601_follower as driver
    from tests.test_shutdown import ShutdownTests

    robot, positions, calls = ShutdownTests().make_robot()
    for name, value in zip(native_homing.JOINTS, LAST_RUN):
        positions[name] = float(value)
    clock = SimpleNamespace(now=100.)
    def sleep(dt):
        clock.now += dt
    timer = SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now, sleep=sleep)
    for module in (native_homing, front_home, startup_home, shutdown, driver):
        monkeypatch.setattr(module, 'time', timer)
    monkeypatch.setattr(native_homing, 'B601HomeGeometry', lambda: codec)
    return robot, positions, calls, clock


@pytest.mark.parametrize('phase', ['startup', 'shutdown'])
def test_coordinated_entry_and_exit_finish_with_original_gripper_refinement(codec, monkeypatch, phase):
    from startup_home import home_before_policy
    from shutdown import disconnect_with_reset
    from wire import JOINTS
    robot, positions, calls, clock = make_home_robot(codec, monkeypatch)
    events = []
    event = lambda kind, **fields: events.append((kind, fields))
    if phase == 'startup':
        result = {}
        home_before_policy(robot, robot._feedback_monitor, event, result)
    else:
        result = disconnect_with_reset(robot, event)
    assert result['ok'] and result['zero_verified']
    assert result['home_forward_limit_m'] == .5 and result['home_max_speed_deg_s'] == 40
    assert result['home_phase_timeout_s'] == 65
    assert any(k == 'home_forward_complete' for k, _ in events)
    assert sum(k == 'driver_home' and f.get('message') == 'safe_zero done.' for k, f in events) == 1
    targets = np.array([[value[j] for j in JOINTS] for kind, value in calls if kind == 'action'])
    assert np.max(front_home.tool_positions(codec, targets[:, :6])[:, 0]) < .47
    assert np.max(abs(np.diff(targets[:, :6], axis=0))) <= 40 / 30 + 1e-6
    assert targets[0, 6] == pytest.approx(LAST_RUN[6], rel=0, abs=1e-10)
    assert np.allclose(targets[-1], np.zeros(7))
    assert not getattr(robot, '_b601_home_active', False)
    assert clock.now < 165
    if phase == 'shutdown':
        assert sum(k == 'disable' for k, _ in calls) == 7
        assert result['disconnected']
    else:
        robot.bus = None


@pytest.mark.parametrize('fault', ['command', 'feedback'])
def test_coordinated_fault_disables_without_starting_native_fallback(codec, monkeypatch, fault):
    from shutdown import disconnect_with_reset
    from unittest.mock import Mock
    robot, positions, calls, clock = make_home_robot(codec, monkeypatch)
    native = robot.safe_zero
    robot.safe_zero = Mock(wraps=native)
    original = robot.send_action
    count = 0
    def send(action):
        nonlocal count
        count += 1
        if count == 4:
            if fault == 'command':
                raise RuntimeError('injected command failure')
            def failed():
                raise RuntimeError('injected feedback failure')
            robot._feedback_monitor.refresh_disabled = failed
        return original(action)
    robot.send_action = send
    result = disconnect_with_reset(robot, lambda *a, **kw: None)
    assert not result['ok'] and result['disconnected']
    assert any('injected' in error for error in result['errors'])
    robot.safe_zero.assert_not_called()
    assert sum(k == 'disable' for k, _ in calls) == 7
    assert not getattr(robot, '_b601_home_active', False)


def test_unequal_joint_tracking_lag_retains_forward_clearance(codec, monkeypatch):
    from shutdown import disconnect_with_reset
    from wire import JOINTS
    robot, positions, calls, clock = make_home_robot(codec, monkeypatch)
    observed = []
    def send(action):
        target = np.array([action.get(j+'.pos', positions[j]/robot.config.joint_directions[j])
                           * robot.config.joint_directions[j] for j in JOINTS])
        current = np.array([positions[j] for j in JOINTS])
        current += (target-current) * [.5, .08, .2, .6, .6, .6, 1.]
        positions.update(dict(zip(JOINTS, current)))
        observed.append(current.copy())
        return dict(zip((j+'.pos' for j in JOINTS), target))
    robot.send_action = send
    result = disconnect_with_reset(robot, lambda *a, **kw: None)
    assert result['ok'], result
    assert np.max(front_home.tool_positions(codec, np.array(observed)[:, :6])[:, 0]) < .5
    assert clock.now < 165


def test_no_feasible_path_dispatches_no_arm_targets(codec, monkeypatch):
    from shutdown import disconnect_with_reset
    from unittest.mock import Mock
    from wire import JOINTS
    class BlockedFK:
        chain = codec.fk.chain
        def __call__(self, joints):
            joints = np.asarray(joints)
            pose = np.broadcast_to(np.eye(4), (*joints.shape[:-1], 4, 4)).copy()
            pose[..., 0, 3] = .30 + .25 * np.sin(2 * joints[..., 0])
            pose[..., 2, 3] = .2
            return pose
    robot, positions, calls, clock = make_home_robot(codec, monkeypatch)
    positions.update(dict(zip(JOINTS, [90., 0., 0., 0., 0., 0., 0.])))
    orig_safe_zero = robot.safe_zero
    robot.safe_zero = Mock(wraps=orig_safe_zero)
    codec.fk = BlockedFK()
    result = disconnect_with_reset(robot, lambda *a, **kw: None)
    assert result['ok']
    robot.safe_zero.assert_called_once_with(exit_on_complete=False)
    assert sum(k == 'disable' for k, _ in calls) == 7


def test_forward_timeout_cleans_up_and_cannot_retry_native_home(codec, monkeypatch):
    import native_homing
    from shutdown import disconnect_with_reset
    from unittest.mock import Mock
    robot, positions, calls, clock = make_home_robot(codec, monkeypatch)
    original = native_homing.NativeHome.__init__
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.shutdown_cfg.home_timeout_s = .1
    monkeypatch.setattr(native_homing.NativeHome, '__init__', init)
    robot.safe_zero = Mock(side_effect=AssertionError('must not retry'))
    result = disconnect_with_reset(robot, lambda *a, **kw: None)
    assert not result['ok'] and result['disconnected']
    assert any('homing timeout' in error for error in result['errors'])
    robot.safe_zero.assert_not_called()
    assert sum(k == 'disable' for k, _ in calls) == 7
    assert not getattr(robot, '_b601_home_active', False)
