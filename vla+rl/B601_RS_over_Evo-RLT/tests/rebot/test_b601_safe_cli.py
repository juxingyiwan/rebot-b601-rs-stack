"""Offline unit tests for scripts/b601_safe_cli.py (no real hardware access)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import Mock

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_PATH = REPO_ROOT / "scripts" / "b601_safe_cli.py"

_spec = importlib.util.spec_from_file_location("b601_safe_cli", CLI_PATH)
assert _spec is not None and _spec.loader is not None
b601_safe_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b601_safe_cli)

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)


def _robstride_status_arb_id(motor_id: int, mode: int) -> int:
    return (2 << 24) | ((mode & 0x3) << 22) | ((motor_id & 0xFF) << 8) | 0xFD


class FakeMotor:
    def __init__(self, name: str, motor_id: int, history: list[str], mode: int = 2, stay_enabled_rounds: int = 0):
        self.name = name
        self.motor_id = motor_id
        self.history = history
        self.mode = mode
        self.stay_enabled_rounds = stay_enabled_rounds
        self.disable_calls = 0
        self.clear_calls = 0
        self.close_calls = 0

    def disable(self):
        self.disable_calls += 1
        self.history.append(f"disable:{self.name}")
        if self.disable_calls > self.stay_enabled_rounds:
            self.mode = 0

    def request_feedback(self):
        self.history.append(f"req:{self.name}")

    def get_state(self):
        return SimpleNamespace(arbitration_id=_robstride_status_arb_id(self.motor_id, self.mode))

    def clear_error(self):
        self.clear_calls += 1
        self.history.append(f"clear:{self.name}")

    def close(self):
        self.close_calls += 1
        self.history.append(f"close:{self.name}")


class FakeBus:
    def __init__(self, history: list[str], motors: dict[str, FakeMotor]):
        self.history = history
        self.motors = motors
        self.disable_all_calls = 0
        self.close_bus_calls = 0
        self.close_calls = 0

    def disable_all(self):
        self.disable_all_calls += 1
        self.history.append("bus.disable_all")
        for m in self.motors.values():
            if m.disable_calls >= m.stay_enabled_rounds:
                m.mode = 0

    def poll_feedback_once(self):
        self.history.append("bus.poll")

    def close_bus(self):
        self.close_bus_calls += 1
        self.history.append("bus.close_bus")

    def close(self):
        self.close_calls += 1
        self.history.append("bus.close")


def _make_fake_robot(*, safe_zero_fn=None, stay_enabled_rounds: int = 0, cam_connected: bool = True):
    history: list[str] = []
    motors = {
        name: FakeMotor(name, idx, history, mode=2, stay_enabled_rounds=stay_enabled_rounds)
        for idx, name in enumerate(JOINTS, start=1)
    }
    bus = FakeBus(history, motors)
    cam = SimpleNamespace(
        is_connected=cam_connected,
        thread=None,
        disconnect=Mock(side_effect=lambda: history.append("cam.disconnect")),
    )
    robot = SimpleNamespace(
        config=SimpleNamespace(disable_torque_on_disconnect=True),
        motor_type="rs",
        motors=motors,
        bus=bus,
        cameras={"front": cam},
        _in_safe_zero=False,
        _emergency_disable_requested=False,
        _skip_safe_zero_on_disconnect=False,
    )
    robot.safe_zero = (
        Mock(side_effect=lambda **kw: history.append("safe_zero"))
        if safe_zero_fn is None
        else safe_zero_fn
    )
    robot.disconnect = lambda: b601_safe_cli.safe_disconnect(robot)
    return robot, motors, bus, cam, history


def test_safe_disconnect_homes_disables_reverse_order_and_is_idempotent():
    robot, motors, bus, cam, history = _make_fake_robot(cam_connected=False)

    b601_safe_cli.safe_disconnect(robot)

    assert robot.bus is None
    assert history[0] == "safe_zero"
    disable_events = [item for item in history if item.startswith("disable:")]
    assert disable_events == [f"disable:{name}" for name in reversed(JOINTS)]
    assert bus.disable_all_calls == 1
    assert bus.close_bus_calls == 1
    assert bus.close_calls == 1
    assert all(m.mode == 0 and m.clear_calls == 1 and m.close_calls == 1 for m in motors.values())
    cam.disconnect.assert_not_called()

    b601_safe_cli.safe_disconnect(robot)
    assert bus.close_calls == 1


def test_safe_disconnect_shields_repeated_sigint_during_safe_zero():
    robot, motors, bus, _, history = _make_fake_robot()

    def interrupted_safe_zero(exit_on_complete=False):
        history.append("safe_zero_start")
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        history.append("safe_zero_end")

    robot.safe_zero = interrupted_safe_zero
    b601_safe_cli.safe_disconnect(robot)

    assert "safe_zero_end" in history
    assert robot.bus is None
    assert all(m.mode == 0 and m.disable_calls >= 1 for m in motors.values())
    assert bus.close_bus_calls == 1


def test_safe_disconnect_still_disables_when_safe_zero_raises_base_exception():
    robot, motors, bus, _, _ = _make_fake_robot(
        safe_zero_fn=Mock(side_effect=KeyboardInterrupt("simulated nested interrupt"))
    )

    b601_safe_cli.safe_disconnect(robot)

    assert robot.bus is None
    assert all(m.mode == 0 and m.disable_calls >= 1 for m in motors.values())
    assert bus.close_bus_calls == 1


def test_safe_disconnect_retries_when_robstride_feedback_stays_enabled():
    robot, motors, _, _, _ = _make_fake_robot(stay_enabled_rounds=2)

    b601_safe_cli.safe_disconnect(robot)

    assert all(m.mode == 0 for m in motors.values())
    assert all(m.disable_calls >= 2 for m in motors.values())


def test_stop_log_say_non_blocking_and_video_exit_shielded(tmp_path):
    b601_safe_cli.install_safety_patches(("lerobot.scripts.lerobot_record",))
    import lerobot.scripts.lerobot_record as lr_mod
    from lerobot.datasets.video_utils import VideoEncodingManager
    from lerobot_robot_seeed_b601.seeed_b601_follower import SeeedB601FollowerBase
    from lerobot_teleoperator_rebot_arm_102.rebot_arm_102_leader import RebotArm102Leader

    assert SeeedB601FollowerBase.disconnect is b601_safe_cli.safe_disconnect
    assert RebotArm102Leader.disconnect is b601_safe_cli.safe_leader_disconnect

    lr_mod.log_say("Stop recording", play_sounds=True, blocking=True)

    seen = []

    class DummyMeta:
        video_keys = []

    class DummyDataset:
        def __init__(self):
            self.writer = None
            self.root = tmp_path
            self.meta = DummyMeta()
            self.num_episodes = 0

        def finalize(self):
            signal.raise_signal(signal.SIGINT)
            seen.append("finalized")

    with VideoEncodingManager(DummyDataset()) as mgr:
        mgr.__exit__(KeyboardInterrupt, KeyboardInterrupt(), None)
        mgr.dataset = SimpleNamespace(writer=None, root=tmp_path, finalize=lambda: None)

    assert seen == ["finalized"]


def test_run_cli_fallback_cleanup_runs_even_if_upstream_aborts_before_disconnect(monkeypatch):
    b601_safe_cli.install_safety_patches(("lerobot.scripts.lerobot_record",))
    robot, motors, bus, cam, _ = _make_fake_robot(cam_connected=True)
    teleop_bus = SimpleNamespace(unlock=Mock(), close=Mock())
    teleop = SimpleNamespace(
        bus=teleop_bus,
        config=SimpleNamespace(joint_ids={"a": 0, "b": 1}),
    )

    def fake_main():
        b601_safe_cli._track_unique(b601_safe_cli._TRACKED_ROBOTS, robot)
        b601_safe_cli._track_unique(b601_safe_cli._TRACKED_TELEOPS, teleop)
        raise KeyboardInterrupt("aborted before upstream finally reached robot.disconnect")

    monkeypatch.setattr(b601_safe_cli, "_shutdown_rerun_safely", Mock())
    import lerobot.scripts.lerobot_record as lr_mod

    monkeypatch.setattr(lr_mod, "main", fake_main)
    rc = b601_safe_cli.run_cli(["record"])

    assert rc == 130
    assert robot.bus is None
    assert teleop.bus is None
    assert all(m.mode == 0 for m in motors.values())
    assert bus.close_bus_calls == 1
    cam.disconnect.assert_called_once()
    assert teleop_bus.unlock.call_count == 2
    teleop_bus.close.assert_called_once()
def test_check_policy_runs_without_hardware(monkeypatch, tmp_path, capsys):
    import json
    import sys
    import types
    import torch

    model_dir = tmp_path / "mock_ckpt"
    model_dir.mkdir()

    cfg = SimpleNamespace(
        type="wall_oss_05",
        device="cpu",
        use_relative_actions=True,
        input_features={
            "observation.state": SimpleNamespace(shape=(7,)),
            "observation.images.front": SimpleNamespace(shape=(3, 480, 640)),
        },
        output_features={"action": SimpleNamespace(shape=(7,))},
    )

    class FakePolicy:
        def eval(self):
            return self

        def predict_action_chunk(self, inputs):
            assert "observation.state" in inputs
            return torch.ones((1, 32, 7), dtype=torch.float32)

    fake_policy_cls = SimpleNamespace(from_pretrained=Mock(return_value=FakePolicy()))
    fake_configs_mod = types.ModuleType("lerobot.configs.policies")
    fake_configs_mod.PreTrainedConfig = SimpleNamespace(from_pretrained=Mock(return_value=cfg))
    fake_factory_mod = types.ModuleType("lerobot.policies.factory")
    fake_factory_mod.make_pre_post_processors = Mock(return_value=(lambda x: x, lambda x: x))
    fake_factory_mod.get_policy_class = Mock(return_value=fake_policy_cls)

    monkeypatch.setattr(b601_safe_cli, "install_safety_patches", Mock())
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", fake_configs_mod)
    monkeypatch.setitem(sys.modules, "lerobot.policies.factory", fake_factory_mod)

    rc = b601_safe_cli.run_cli(
        ["check-policy", f"--policy.path={model_dir}", "--policy.device=cpu"]
    )
    assert rc == 0
    assert b601_safe_cli._TRACKED_ROBOTS == []
    assert b601_safe_cli._TRACKED_TELEOPS == []

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["hardware_connected"] is False
    assert payload["chunk_shape"] == [1, 32, 7]
    assert payload["use_relative_actions"] is True



def _make_kinematic_robot(*, initial_deg: dict[str, float]):
    history: list[str] = []
    motors = {}
    for idx, name in enumerate(JOINTS, start=1):
        m = FakeMotor(name, idx, history, mode=2)
        m._pos_rad = math.radians(initial_deg.get(name, 0.0))

        def _make_get_state(motor_ref):
            return lambda: SimpleNamespace(
                arbitration_id=_robstride_status_arb_id(motor_ref.motor_id, motor_ref.mode),
                pos=motor_ref._pos_rad,
            )

        m.get_state = _make_get_state(m)
        motors[name] = m

    bus = FakeBus(history, motors)
    directions = {
        "shoulder_pan": 1.0,
        "shoulder_lift": 1.0,
        "elbow_flex": -1.0,
        "wrist_flex": -1.0,
        "wrist_yaw": -1.0,
        "wrist_roll": 1.0,
        "gripper": 6.0,
    }
    limits = {j: (-180.0, 270.0) for j in JOINTS}
    cam = SimpleNamespace(
        is_connected=True,
        thread=None,
        disconnect=Mock(side_effect=lambda: history.append("cam.disconnect")),
    )
    robot = SimpleNamespace(
        config=SimpleNamespace(
            disable_torque_on_disconnect=True,
            joint_directions=directions,
            joint_limits=limits,
        ),
        motor_type="rs",
        motors=motors,
        bus=bus,
        cameras={"front": cam},
        _in_safe_zero=False,
        _emergency_disable_requested=False,
        _skip_safe_zero_on_disconnect=False,
        _gripper_prev_target_pos=0.5,
        _gripper_prev_filtered_target_vel=0.2,
    )

    def fake_safe_zero(exit_on_complete=False):
        history.append(f"safe_zero(exit={exit_on_complete})")
        for name in JOINTS:
            if name != "gripper":
                motors[name]._pos_rad = 0.0

    def fake_send_action(action):
        history.append("send_action")
        for name in JOINTS:
            key = f"{name}.pos"
            if key in action:
                motors[name]._pos_rad = math.radians(float(action[key]) * directions[name])
        if not getattr(robot, "_in_b601_homing", False) and not getattr(robot, "_in_safe_zero", False):
            robot._b601_at_verified_zero = False
        return action

    robot.safe_zero = fake_safe_zero
    robot.send_action = fake_send_action
    robot.disconnect = lambda: b601_safe_cli.safe_disconnect(robot)
    return robot, motors, bus, history


def test_home_follower_to_zero_closes_gripper_and_keeps_torque_enabled(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    robot, motors, bus, history = _make_kinematic_robot(
        initial_deg={"shoulder_lift": 35.0, "elbow_flex": 42.0, "gripper": 90.0}
    )

    did_home = b601_safe_cli.home_follower_to_zero(robot, reason="测试预回零")

    assert did_home is True
    assert history[0] == "safe_zero(exit=False)"
    assert "send_action" in history
    assert all(abs(math.degrees(m._pos_rad)) < 1e-6 for m in motors.values())
    assert all(m.mode == 2 and m.disable_calls == 0 for m in motors.values())
    assert bus.disable_all_calls == 0
    assert robot._b601_at_verified_zero is True
    assert robot._gripper_prev_target_pos == 0.0
    assert robot._gripper_prev_filtered_target_vel == 0.0


def test_wrapped_connect_and_record_loop_auto_home_before_every_episode_and_on_reset(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    b601_safe_cli.install_safety_patches(("lerobot.scripts.lerobot_record",))
    import lerobot.scripts.lerobot_record as lr_mod
    from lerobot_robot_seeed_b601.seeed_b601_follower import SeeedB601FollowerBase

    assert getattr(SeeedB601FollowerBase.connect, "_b601_safe_wrapped", False)
    assert getattr(SeeedB601FollowerBase.send_action, "_b601_safe_wrapped", False)
    assert getattr(lr_mod.record_loop, "_b601_safe_wrapped", False)

    monkeypatch.setattr(b601_safe_cli, "_AUTO_HOME_ON_CONNECT", True)
    robot, motors, _, _ = _make_kinematic_robot(
        initial_deg={"shoulder_pan": 18.0, "gripper": 60.0}
    )
    events_log: list[str] = []

    orig_safe_zero = robot.safe_zero

    def tracked_safe_zero(exit_on_complete=False):
        events_log.append("safe_zero")
        return orig_safe_zero(exit_on_complete=exit_on_complete)

    robot.safe_zero = tracked_safe_zero

    policy = SimpleNamespace(reset=Mock(side_effect=lambda: events_log.append("policy.reset")))
    pre = SimpleNamespace(reset=Mock(side_effect=lambda: events_log.append("pre.reset")))
    post = SimpleNamespace(reset=Mock(side_effect=lambda: events_log.append("post.reset")))
    dataset = SimpleNamespace(num_episodes=0)

    def fake_record_loop(**kwargs):
        if kwargs.get("policy") is not None:
            events_log.append(f"ep{dataset.num_episodes}_start_deg={round(math.degrees(motors['gripper']._pos_rad), 1)}")
            robot.send_action({"shoulder_lift.pos": 45.0, "gripper.pos": 15.0})
            dataset.num_episodes += 1
        else:
            events_log.append("reset_loop")

    wrapped_loop = b601_safe_cli._wrap_record_loop(fake_record_loop)

    # Simulate wrapped connect() behavior triggering startup homing
    class DummyFollower:
        def connect(self, calibrate=True):
            return None

    DummyFollower.connect = lambda self, calibrate=True: events_log.append("orig_connect")
    b601_safe_cli._wrap_follower_connect(DummyFollower)
    dummy = SimpleNamespace(
        config=robot.config,
        motor_type=robot.motor_type,
        motors=motors,
        bus=robot.bus,
        cameras=robot.cameras,
        _in_safe_zero=False,
        _emergency_disable_requested=False,
        _skip_safe_zero_on_disconnect=False,
        safe_zero=tracked_safe_zero,
        send_action=robot.send_action,
    )
    DummyFollower.connect(dummy, calibrate=True)
    assert events_log == ["orig_connect", "safe_zero"]
    assert dummy._b601_at_verified_zero is True
    assert all(abs(math.degrees(m._pos_rad)) < 1e-6 for m in motors.values())

    # Synchronize verified zero flag onto robot mock and run Episode 1 at zero (skips duplicate safe_zero)
    robot._b601_at_verified_zero = True
    wrapped_loop(
        robot=robot,
        events={"stop_recording": False},
        policy=policy,
        teleop=None,
        preprocessor=pre,
        postprocessor=post,
        dataset=dataset,
    )
    assert math.degrees(motors["shoulder_lift"]._pos_rad) == 45.0
    assert math.degrees(motors["gripper"]._pos_rad) == 90.0
    assert robot._b601_at_verified_zero is False

    # Inter-episode reset loop automatically homes 7 axes back to zero
    wrapped_loop(robot=robot, events={"stop_recording": False}, policy=None, teleop=None, dataset=dataset)
    assert events_log.count("safe_zero") == 2
    assert all(abs(math.degrees(m._pos_rad)) < 1e-6 for m in motors.values())

    # Simulate external disturbance / rerecord drift before Episode 2 (reset_time_s=0 case)
    motors["shoulder_pan"]._pos_rad = math.radians(22.0)
    motors["gripper"]._pos_rad = math.radians(72.0)

    # Episode 2 automatically detects non-zero state and homes all 7 axes before inference starts
    wrapped_loop(
        robot=robot,
        events={"stop_recording": False},
        policy=policy,
        teleop=None,
        preprocessor=pre,
        postprocessor=post,
        dataset=dataset,
    )
    assert events_log.count("safe_zero") == 3
    assert "ep1_start_deg=0.0" in events_log
    assert policy.reset.call_count == 2
    assert pre.reset.call_count == 2
    assert post.reset.call_count == 2

    # Final disconnect homes after Episode 2 motion and disables all 7 axes cleanly
    b601_safe_cli.safe_disconnect(robot)
    assert events_log.count("safe_zero") == 4
    assert all(m.mode == 0 for m in motors.values())


def test_pre_inference_homing_finishes_safe_zero_before_reraising_sigint(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    robot, motors, bus, history = _make_kinematic_robot(
        initial_deg={"shoulder_lift": 30.0, "gripper": 75.0}
    )

    def interrupted_safe_zero(exit_on_complete=False):
        history.append("safe_zero_start")
        signal.raise_signal(signal.SIGINT)
        for name in JOINTS:
            if name != "gripper":
                motors[name]._pos_rad = 0.0
        history.append("safe_zero_end")

    robot.safe_zero = interrupted_safe_zero

    try:
        b601_safe_cli.home_follower_to_zero(
            robot,
            reason="推理前自动回零",
            skip_if_verified=False,
            reraise_keyboard_interrupt=True,
        )
        raise AssertionError("Expected KeyboardInterrupt after homing completed")
    except KeyboardInterrupt:
        pass

    assert "safe_zero_end" in history
    assert all(abs(math.degrees(m._pos_rad)) < 1e-6 for m in motors.values())
    assert robot._b601_at_verified_zero is True
    assert all(m.mode == 2 for m in motors.values())

    # Disconnect after KeyboardInterrupt disables all 7 axes without double-homing
    b601_safe_cli.safe_disconnect(robot)
    assert history.count("safe_zero_start") == 1
    assert all(m.mode == 0 and m.disable_calls >= 1 for m in motors.values())
    assert bus.close_bus_calls == 1

def _attach_configure_methods(motors, history, initial_rad, *, fail_enable_joint=None, param_only_joints=()):
    for name, m in motors.items():
        m._pos_rad = initial_rad[name]
        m.mit_cmds = []
        m.ensure_mode_calls = []
        m.enable_calls = 0

        def _make_ensure_mode(motor_ref, jname):
            def _ensure_mode(mode):
                motor_ref.ensure_mode_calls.append(mode)
                history.append(f"ensure_mode:{jname}")
            return _ensure_mode

        def _make_enable(motor_ref, jname):
            def _enable():
                motor_ref.enable_calls += 1
                history.append(f"enable:{jname}")
                if jname == fail_enable_joint:
                    raise RuntimeError(f"CAN timeout on {jname} enable")
                motor_ref.mode = 2
            return _enable

        def _make_send_mit(motor_ref, jname):
            def _send_mit(pos, vel, kp, kd, tau):
                motor_ref.mit_cmds.append((pos, vel, kp, kd, tau))
                history.append(f"send_mit:{jname}:{pos:.4f}:{kp}:{kd}")
            return _send_mit

        def _make_get_state(motor_ref, jname):
            def _get_state():
                if jname in param_only_joints and motor_ref.mode == 0:
                    return None
                return SimpleNamespace(
                    arbitration_id=_robstride_status_arb_id(motor_ref.motor_id, motor_ref.mode),
                    pos=motor_ref._pos_rad,
                )
            return _get_state

        def _make_get_param(motor_ref, jname):
            def _get_param(param_id, timeout_ms=150):
                assert param_id == 0x7019
                history.append(f"param_0x7019:{jname}")
                return motor_ref._pos_rad
            return _get_param

        m.ensure_mode = _make_ensure_mode(m, name)
        m.enable = _make_enable(m, name)
        m.send_mit = _make_send_mit(m, name)
        m.get_state = _make_get_state(m, name)
        m.robstride_get_param_f32 = _make_get_param(m, name)


def test_configure_bypasses_bus_enable_all_gripper_zero_refusal_and_holds_measured_pose(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    initial_deg = {"shoulder_pan": -12.5, "shoulder_lift": 35.0, "elbow_flex": -42.0, "gripper": 90.0}
    robot, motors, bus, history = _make_kinematic_robot(initial_deg=initial_deg)
    for m in motors.values():
        m.mode = 0

    initial_rad = {name: math.radians(initial_deg.get(name, 0.0)) for name in JOINTS}
    _attach_configure_methods(
        motors,
        history,
        initial_rad,
        param_only_joints=("shoulder_lift", "gripper"),
    )

    bus.enable_all_calls = 0

    def forbidden_enable_all():
        bus.enable_all_calls += 1
        history.append("bus.enable_all")
        raise RuntimeError(
            "enable_all failed: motor id 7 not at zero position: 90.0000 deg exceeds +-5 deg tolerance, enable refused"
        )

    bus.enable_all = forbidden_enable_all

    class FakeFollowerCls:
        def configure(self):
            self.bus.enable_all()

        def connect(self, calibrate=True):
            self.configure()

    b601_safe_cli._wrap_follower_configure(FakeFollowerCls)
    b601_safe_cli._wrap_follower_connect(FakeFollowerCls)
    robot.configure = lambda: FakeFollowerCls.configure(robot)
    robot.connect = lambda calibrate=True: FakeFollowerCls.connect(robot, calibrate=calibrate)

    prev_auto = b601_safe_cli._AUTO_HOME_ON_CONNECT
    b601_safe_cli._AUTO_HOME_ON_CONNECT = True
    try:
        robot.connect()
    finally:
        b601_safe_cli._AUTO_HOME_ON_CONNECT = prev_auto

    assert bus.enable_all_calls == 0
    assert "bus.enable_all" not in history
    assert "param_0x7019:shoulder_lift" in history
    assert all(m.enable_calls == 1 for m in motors.values())

    for name in JOINTS:
        assert len(motors[name].mit_cmds) >= 2
        pre_cmd = motors[name].mit_cmds[0]
        if name == "gripper":
            assert pre_cmd == (0.0, 0.0, 0.0, 1.5, 0.0)
        else:
            assert math.isclose(pre_cmd[0], initial_rad[name], rel_tol=0.0, abs_tol=1e-9)
            assert pre_cmd[1] == 0.0 and pre_cmd[4] == 0.0 and pre_cmd[2] > 0.0 and pre_cmd[3] > 0.0
        assert history.index(f"ensure_mode:{name}") < history.index(f"enable:{name}")

    assert history.count("safe_zero(exit=False)") == 1
    assert all(abs(math.degrees(m._pos_rad)) < 1e-6 for m in motors.values())
    assert robot._b601_at_verified_zero is True
    assert all(m.mode == 2 for m in motors.values())


def test_configure_disables_already_enabled_motors_if_later_motor_enable_fails(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    initial_deg = {"shoulder_lift": 25.0, "gripper": 45.0}
    robot, motors, bus, history = _make_kinematic_robot(initial_deg=initial_deg)
    for m in motors.values():
        m.mode = 0

    initial_rad = {name: math.radians(initial_deg.get(name, 0.0)) for name in JOINTS}
    _attach_configure_methods(
        motors,
        history,
        initial_rad,
        fail_enable_joint="wrist_yaw",
    )

    bus.enable_all_calls = 0
    bus.enable_all = Mock(side_effect=AssertionError("bus.enable_all must not be called"))

    try:
        b601_safe_cli._configure_robstride_without_zero_gate(robot)
        raise AssertionError("Expected RuntimeError when wrist_yaw enable fails")
    except RuntimeError as exc:
        assert "wrist_yaw" in str(exc)

    assert bus.enable_all_calls == 0
    assert bus.disable_all_calls >= 2
    assert all(m.mode == 0 for m in motors.values())
    for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"):
        assert motors[name].enable_calls == 1
        assert motors[name].disable_calls >= 1

    rollback_tail = [item for item in history[history.index("enable:wrist_yaw"):] if item.startswith("disable:")]
    assert rollback_tail == [
        "disable:wrist_flex",
        "disable:elbow_flex",
        "disable:shoulder_lift",
        "disable:shoulder_pan",
    ]


def test_connect_skips_duplicate_startup_homing_when_reset_b601_already_zeroed(monkeypatch):
    monkeypatch.setattr(b601_safe_cli.time, "sleep", lambda _s: None)
    robot, motors, _, history = _make_kinematic_robot(
        initial_deg={"shoulder_pan": 0.3, "shoulder_lift": -0.1, "gripper": 0.48}
    )

    events_log: list[str] = []
    orig_safe_zero = robot.safe_zero
    orig_send_action = robot.send_action

    def tracked_safe_zero(exit_on_complete=False):
        events_log.append("safe_zero")
        return orig_safe_zero(exit_on_complete=exit_on_complete)

    robot.safe_zero = tracked_safe_zero

    class FakeFollowerCls:
        def send_action(self, action):
            return orig_send_action(action)

        def connect(self, calibrate=True):
            events_log.append("orig_connect")

    b601_safe_cli._wrap_follower_send_action(FakeFollowerCls)
    b601_safe_cli._wrap_follower_connect(FakeFollowerCls)
    robot.send_action = lambda action: FakeFollowerCls.send_action(robot, action)
    robot.connect = lambda calibrate=True: FakeFollowerCls.connect(robot, calibrate=calibrate)

    prev_auto = b601_safe_cli._AUTO_HOME_ON_CONNECT
    b601_safe_cli._AUTO_HOME_ON_CONNECT = True
    try:
        robot.connect()
        assert events_log == ["orig_connect"]
        assert robot._b601_at_verified_zero is True

        policy = SimpleNamespace(reset=Mock(side_effect=lambda: events_log.append("policy.reset")))
        dataset = SimpleNamespace(num_episodes=0)

        def fake_record_loop(**kwargs):
            if kwargs.get("policy") is not None:
                ep = dataset.num_episodes + 1
                events_log.append(f"ep{ep}_start_deg={round(math.degrees(motors['gripper']._pos_rad), 2)}")
                robot.send_action({"shoulder_lift.pos": 30.0, "gripper.pos": 8.0})
                dataset.num_episodes += 1
            else:
                events_log.append("reset_loop")
                motors["gripper"]._pos_rad = math.radians(5.0)

        wrapped_loop = b601_safe_cli._wrap_record_loop(fake_record_loop)
        wrapped_loop(robot=robot, events={}, policy=policy, dataset=dataset)
        wrapped_loop(robot=robot, events={}, policy=None, teleop=None, dataset=dataset)
        wrapped_loop(robot=robot, events={}, policy=policy, dataset=dataset)
    finally:
        b601_safe_cli._AUTO_HOME_ON_CONNECT = prev_auto

    assert events_log == [
        "orig_connect",
        "policy.reset",
        "ep1_start_deg=0.48",
        "safe_zero",
        "reset_loop",
        "safe_zero",
        "policy.reset",
        "ep2_start_deg=0.0",
    ]


def test_gripper_zero_refinement_applies_zero_servo_pi_torque(monkeypatch):
    import time as std_time

    fake_now = [100.0]

    def fake_sleep(dt):
        fake_now[0] += float(dt)

    monkeypatch.setattr(std_time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(b601_safe_cli.time, "sleep", fake_sleep)

    robot, motors, _, _ = _make_kinematic_robot(initial_deg={"gripper": 6.0})
    robot.config.gripper_mit_kp = 1.0
    robot.config.gripper_mit_kd = 0.0
    robot.config.gripper_mit_torque_limit = 3.5
    robot.config.gripper_mit_hold_torque_limit = 1.0

    for name, m in motors.items():
        def _make_state_with_vel(motor_ref):
            return lambda: SimpleNamespace(
                arbitration_id=_robstride_status_arb_id(motor_ref.motor_id, motor_ref.mode),
                pos=motor_ref._pos_rad,
                vel=0.0,
            )

        m.get_state = _make_state_with_vel(m)

    torques_seen: list[float] = []
    friction_nm = 0.25

    class FakeRSFollower:
        def mit_output_torque_limit(self, motor, pos_target):
            state = motor.get_state()
            return 1.0 * (pos_target - state.pos)

    b601_safe_cli._wrap_rs_gripper_torque(FakeRSFollower)
    robot.mit_output_torque_limit = lambda motor, pos_target: FakeRSFollower.mit_output_torque_limit(
        robot, motor, pos_target
    )

    def physics_send_action(action):
        grip = motors["gripper"]
        target_rad = math.radians(float(action["gripper.pos"]) * 6.0)
        tau = robot.mit_output_torque_limit(grip, target_rad)
        torques_seen.append(float(tau))
        if tau < -friction_nm:
            grip._pos_rad = max(0.0, grip._pos_rad + (tau + friction_nm) * 0.08)
        elif tau > friction_nm:
            grip._pos_rad = grip._pos_rad + (tau - friction_nm) * 0.08
        return action

    robot.send_action = physics_send_action

    b601_safe_cli._close_gripper_to_zero_safely(robot)

    final_gripper_deg = math.degrees(motors["gripper"]._pos_rad)
    assert abs(final_gripper_deg) <= 3.0
    assert min(torques_seen) < -friction_nm
    assert not hasattr(robot, "_homing_zero_servo")


def test_run_home_delegates_to_external_reset_b601_tool_when_present(monkeypatch, tmp_path):
    import sys

    fake_script = tmp_path / "reset_b601.sh"
    fake_script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    monkeypatch.setattr(b601_safe_cli, "_EXTERNAL_RESET_B601_SH", fake_script)

    recorded_calls = []

    def fake_subprocess_run(cmd, env=None, **_kwargs):
        recorded_calls.append((cmd, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(b601_safe_cli.subprocess, "run", fake_subprocess_run)

    assert b601_safe_cli.run_cli(["home"]) == 0
    assert b601_safe_cli.run_cli(["home", "--check"]) == 0

    assert recorded_calls[0][0] == ["bash", str(fake_script), "--execute"]
    assert recorded_calls[0][1]["PYTHON_BIN"] == sys.executable
    assert recorded_calls[1][0] == ["bash", str(fake_script), "--check"]
    assert recorded_calls[1][1]["PYTHON_BIN"] == sys.executable


def _write_skeleton_info(root, total_episodes=0, total_frames=0):
    import json

    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(
        json.dumps({"total_episodes": total_episodes, "total_frames": total_frames}),
        encoding="utf-8",
    )


def test_record_pre_and_post_run_clean_aborted_zero_episode_skeleton(monkeypatch, tmp_path):
    monkeypatch.setattr(b601_safe_cli, "install_safety_patches", lambda *_a, **_kw: None)
    monkeypatch.setattr(b601_safe_cli, "_cleanup_tracked_devices", lambda **_kw: None)

    ds_root = tmp_path / "unscrew_the_light_bulb"
    _write_skeleton_info(ds_root, total_episodes=0, total_frames=0)

    seen_pre_exists = []

    def ok_main():
        seen_pre_exists.append(ds_root.exists())

    monkeypatch.setattr(
        b601_safe_cli.importlib,
        "import_module",
        lambda _name: SimpleNamespace(main=ok_main),
    )
    assert b601_safe_cli.run_cli(["record", f"--dataset.root={ds_root}"]) == 0
    assert seen_pre_exists == [False]

    def fail_after_create_main():
        _write_skeleton_info(ds_root, total_episodes=0, total_frames=0)
        raise ConnectionError("camera handshake failed -71")

    monkeypatch.setattr(
        b601_safe_cli.importlib,
        "import_module",
        lambda _name: SimpleNamespace(main=fail_after_create_main),
    )
    import pytest

    with pytest.raises(ConnectionError, match="-71"):
        b601_safe_cli.run_cli(["record", "--dataset.root", str(ds_root)])
    assert not ds_root.exists()


def test_record_never_deletes_nonempty_media_or_resume_datasets(monkeypatch, tmp_path):
    monkeypatch.setattr(b601_safe_cli, "install_safety_patches", lambda *_a, **_kw: None)
    monkeypatch.setattr(b601_safe_cli, "_cleanup_tracked_devices", lambda **_kw: None)
    monkeypatch.setattr(
        b601_safe_cli.importlib,
        "import_module",
        lambda _name: SimpleNamespace(main=lambda: None),
    )

    ds_nonempty = tmp_path / "has_episodes"
    _write_skeleton_info(ds_nonempty, total_episodes=1, total_frames=120)
    assert b601_safe_cli.run_cli(["record", f"--dataset.root={ds_nonempty}"]) == 0
    assert (ds_nonempty / "meta" / "info.json").is_file()

    ds_media = tmp_path / "has_media"
    _write_skeleton_info(ds_media, total_episodes=0, total_frames=0)
    parquet = ds_media / "data" / "chunk-000" / "file-000.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_bytes(b"PAR1")
    assert b601_safe_cli.run_cli(["record", f"--dataset.root={ds_media}"]) == 0
    assert parquet.is_file()

    ds_resume = tmp_path / "resumed_empty"
    _write_skeleton_info(ds_resume, total_episodes=0, total_frames=0)
    assert b601_safe_cli.run_cli(["record", "--resume=true", f"--dataset.root={ds_resume}"]) == 0
    assert (ds_resume / "meta" / "info.json").is_file()


def _make_usb_test_camera_class():
    import threading
    import time
    import numpy as np

    class FakeOpenCVCam:
        def __init__(self, index_or_path):
            self.index_or_path = index_or_path
            self.backend = 0
            self.videocapture = None
            self.thread = None
            self.stop_event = None
            self.frame_lock = threading.Lock()
            self.latest_frame = None
            self.latest_timestamp = None
            self.new_frame_event = threading.Event()
            self.configured_caps = []

        def __str__(self):
            return f"FakeOpenCVCam({self.index_or_path})"

        @property
        def is_connected(self):
            return self.videocapture is not None and self.videocapture.isOpened()

        def _configure_capture_settings(self):
            self.configured_caps.append(self.videocapture)

        def _read_from_hardware(self):
            if self.videocapture is None:
                raise RuntimeError("not initialized")
            ret, frame = self.videocapture.read()
            if not ret:
                raise RuntimeError(f"{self} read failed (status={ret}).")
            return frame

        def _read_loop(self):
            failure_count = 0
            while not self.stop_event.is_set():
                try:
                    frame = self._read_from_hardware()
                    with self.frame_lock:
                        self.latest_frame = np.asarray(frame)
                        self.latest_timestamp = time.perf_counter()
                    self.new_frame_event.set()
                    failure_count = 0
                except RuntimeError as exc:
                    if "not initialized" in str(exc):
                        break
                    if failure_count <= 10:
                        failure_count += 1
                    else:
                        raise

        def async_read(self, timeout_ms=200):
            if not self.is_connected:
                raise RuntimeError("not connected")
            if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
                raise TimeoutError("timed out")
            with self.frame_lock:
                self.new_frame_event.clear()
                return self.latest_frame.copy()

        def start(self, initial_cap):
            self.videocapture = initial_cap
            self._configure_capture_settings()
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self._read_loop, daemon=True)
            self.thread.start()

        def stop(self):
            if self.stop_event is not None:
                self.stop_event.set()
            if self.thread is not None:
                self.thread.join(timeout=2.0)
            if self.videocapture is not None:
                self.videocapture.release()
                self.videocapture = None

    b601_safe_cli._wrap_opencv_camera_usb_recovery(FakeOpenCVCam)
    return FakeOpenCVCam


def test_opencv_camera_usb_micro_disconnect_recovers_seamlessly(monkeypatch, tmp_path):
    import time
    import cv2
    import numpy as np

    FakeCam = _make_usb_test_camera_class()
    dev_link = tmp_path / "by_id_side_cam"
    dev_link.write_text("cam0", encoding="utf-8")

    class Capture1:
        def __init__(self):
            self.calls = 0
            self.released = False

        def isOpened(self):
            return not self.released

        def read(self):
            self.calls += 1
            if self.calls <= 3:
                time.sleep(0.01)
                return True, np.full((4, 4, 3), 10, dtype=np.uint8)
            if dev_link.exists():
                dev_link.unlink()
            return False, None

        def release(self):
            self.released = True

    class Capture2:
        def __init__(self):
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, np.full((4, 4, 3), 77, dtype=np.uint8)

        def release(self):
            self.released = True

    cap1 = Capture1()
    cap2 = Capture2()
    reopen_attempts = 0

    def fake_video_capture(path, _backend=0):
        nonlocal reopen_attempts
        reopen_attempts += 1
        assert path == str(dev_link)
        return cap2

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    cam = FakeCam(str(dev_link))
    cam.start(cap1)
    try:
        first = cam.async_read(timeout_ms=1000)
        assert int(first[0, 0, 0]) == 10

        deadline = time.monotonic() + 1.0
        while cap1.calls < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert cap1.calls >= 4

        time.sleep(0.15)
        assert cam.is_connected is True
        bridged = cam.async_read(timeout_ms=50)
        assert int(bridged[0, 0, 0]) == 10

        # Simulate udev restoring the symlink with a new /dev/videoN node
        dev_link.write_text("cam3", encoding="utf-8")
        deadline = time.monotonic() + 2.0
        got_new = False
        while time.monotonic() < deadline:
            frame = cam.async_read(timeout_ms=200)
            if int(frame[0, 0, 0]) == 77:
                got_new = True
                break
            time.sleep(0.02)

        assert got_new is True
        assert cap1.released is True
        assert reopen_attempts == 1
        assert cam.configured_caps == [cap1, cap2]
    finally:
        cam.stop()


def test_opencv_camera_permanent_disconnect_exits_after_timeout(monkeypatch, tmp_path):
    import time
    import cv2
    import numpy as np

    FakeCam = _make_usb_test_camera_class()
    FakeCam._b601_reconnect_timeout_s = 0.2
    dev_link = tmp_path / "missing_cam"
    dev_link.write_text("cam0", encoding="utf-8")

    class BrokenCap:
        def __init__(self):
            self.released = False

        def isOpened(self):
            return not self.released

        def read(self):
            dev_link.unlink(missing_ok=True)
            return False, None

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_a, **_kw: BrokenCap())
    cam = FakeCam(str(dev_link))
    cap = BrokenCap()
    with cam.frame_lock:
        cam.latest_frame = np.zeros((4, 4, 3), dtype=np.uint8)
    cam.start(cap)

    t0 = time.monotonic()
    try:
        cam.thread.join(timeout=1.5)
    finally:
        cam.stop()
    elapsed = time.monotonic() - t0
    assert not cam.thread.is_alive()
    assert elapsed < 0.8
    assert cap.released is True
    assert cam.is_connected is False


def test_parse_episode_indices_accepts_json_and_csv_and_rejects_invalid():
    import pytest

    assert b601_safe_cli._parse_episode_indices("[18]") == [18]
    assert b601_safe_cli._parse_episode_indices("[18, 4, 18]") == [4, 18]
    assert b601_safe_cli._parse_episode_indices("18") == [18]
    assert b601_safe_cli._parse_episode_indices("4, 18") == [4, 18]

    for bad in ("", "[]", "[-1]", "[true]", "1.5", "[1.5]", '{"a": 1}', "4,"):
        with pytest.raises(ValueError):
            b601_safe_cli._parse_episode_indices(bad)


def test_safe_copy_and_reindex_videos_trims_overhang_and_rejects_short_span(monkeypatch, tmp_path):
    import pytest
    from lerobot.datasets import dataset_tools

    src_root = tmp_path / "src_ds"
    dst_root = tmp_path / "dst_ds"
    for fidx in (0, 1):
        vp = src_root / "videos" / "observation.images.front" / "chunk-000" / f"file-00{fidx}.mp4"
        vp.parent.mkdir(parents=True, exist_ok=True)
        vp.write_bytes(f"mp4-{fidx}".encode("ascii"))

    episodes = [
        {
            "length": 100,
            "videos/observation.images.front/chunk_index": 0,
            "videos/observation.images.front/file_index": 0,
            "videos/observation.images.front/from_timestamp": 0.0,
            "videos/observation.images.front/to_timestamp": 100.0 / 30.0,
        },
        {
            "length": 673,
            "videos/observation.images.front/chunk_index": 0,
            "videos/observation.images.front/file_index": 0,
            "videos/observation.images.front/from_timestamp": 100.0 / 30.0,
            "videos/observation.images.front/to_timestamp": (100.0 + 813.0) / 30.0,
        },
        {
            "length": 145,
            "videos/observation.images.front/chunk_index": 0,
            "videos/observation.images.front/file_index": 0,
            "videos/observation.images.front/from_timestamp": 913.0 / 30.0,
            "videos/observation.images.front/to_timestamp": (913.0 + 1327.0) / 30.0,
        },
        {
            "length": 200,
            "videos/observation.images.front/chunk_index": 0,
            "videos/observation.images.front/file_index": 1,
            "videos/observation.images.front/from_timestamp": 0.0,
            "videos/observation.images.front/to_timestamp": 200.0 / 30.0,
        },
    ]

    src_dataset = SimpleNamespace(
        root=src_root,
        meta=SimpleNamespace(
            fps=30,
            total_episodes=4,
            video_keys=["observation.images.front"],
            video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            features={"observation.images.front": {"info": {"video.codec": "av1"}}},
            episodes=episodes,
        ),
    )
    dst_meta = SimpleNamespace(
        root=dst_root,
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    )

    reencode_calls = []

    def _fake_keep(input_path, output_path, ranges, fps, vcodec, pix_fmt):
        reencode_calls.append((input_path, output_path, ranges, fps, vcodec, pix_fmt))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"reencoded")

    monkeypatch.setattr(dataset_tools, "_keep_episodes_from_video_with_av", _fake_keep)

    mapping = {0: 0, 1: 1, 3: 2}
    meta_out = b601_safe_cli._safe_copy_and_reindex_videos(src_dataset, dst_meta, mapping)

    assert len(reencode_calls) == 1
    assert reencode_calls[0][2] == [(0, 100), (100, 773)]
    assert reencode_calls[0][4] == "libsvtav1"
    assert (dst_root / "videos/observation.images.front/chunk-000/file-001.mp4").read_bytes() == b"mp4-1"
    assert meta_out[0]["videos/observation.images.front/from_timestamp"] == 0.0
    assert meta_out[1]["videos/observation.images.front/from_timestamp"] == pytest.approx(100.0 / 30.0)
    assert meta_out[1]["videos/observation.images.front/to_timestamp"] == pytest.approx(773.0 / 30.0)

    episodes[1]["videos/observation.images.front/to_timestamp"] = (100.0 + 670.0) / 30.0
    with pytest.raises(ValueError, match="video span 670 < parquet length 673"):
        b601_safe_cli._safe_copy_and_reindex_videos(src_dataset, dst_meta, mapping)


def test_delete_episodes_atomic_rollback_on_failure(monkeypatch, tmp_path):
    import json
    import pytest
    from lerobot.datasets import dataset_tools, lerobot_dataset

    src_root = tmp_path / "ds"
    (src_root / "meta").mkdir(parents=True)
    (src_root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 3}), encoding="utf-8")
    (src_root / "data" / "chunk-000").mkdir(parents=True)
    (src_root / "data" / "chunk-000" / "file-000.parquet").write_text("orig", encoding="utf-8")

    backup_root = tmp_path / "ds_old"
    backup_root.mkdir()
    (backup_root / "marker.txt").write_text("prior_backup", encoding="utf-8")

    fake_src_ds = SimpleNamespace(
        meta=SimpleNamespace(
            total_episodes=3,
            episodes=[{"length": 10}, {"length": 12}, {"length": 14}],
            root=src_root,
        )
    )
    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", lambda *_a, **_kw: fake_src_ds)

    orig_copy_fn = dataset_tools._copy_and_reindex_videos

    def _failing_delete(_ds, *, episode_indices, output_dir, repo_id):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "partial.txt").write_text("partial", encoding="utf-8")
        raise RuntimeError("boom")

    monkeypatch.setattr(dataset_tools, "delete_episodes", _failing_delete)

    with pytest.raises(RuntimeError, match="boom"):
        b601_safe_cli._run_delete_episodes(
            ["--repo_id=local/ds", f"--root={src_root}", "--episode_indices=[1]"]
        )

    assert (src_root / "data" / "chunk-000" / "file-000.parquet").read_text(encoding="utf-8") == "orig"
    assert (backup_root / "marker.txt").read_text(encoding="utf-8") == "prior_backup"
    assert dataset_tools._copy_and_reindex_videos is orig_copy_fn
    assert not list(tmp_path.glob(".ds.edit_tmp_*"))


def test_delete_episodes_refuses_corrupted_empty_source_protecting_backup(tmp_path):
    import json
    import pytest

    src_root = tmp_path / "ds"
    (src_root / "meta").mkdir(parents=True)
    (src_root / "meta" / "info.json").write_text(json.dumps({"total_episodes": 0}), encoding="utf-8")

    backup_root = tmp_path / "ds_old"
    backup_root.mkdir()
    (backup_root / "marker.txt").write_text("keep_me", encoding="utf-8")

    with pytest.raises(RuntimeError, match="refusing to modify or overwrite backup"):
        b601_safe_cli._run_delete_episodes(
            ["--repo_id=local/ds", f"--root={src_root}", "--episode_indices=[18]"]
        )

    assert (backup_root / "marker.txt").read_text(encoding="utf-8") == "keep_me"
