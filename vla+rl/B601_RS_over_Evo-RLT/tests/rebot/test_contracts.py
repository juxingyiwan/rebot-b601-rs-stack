"""Factory/layer boundaries and maintenance scopes, without real hardware."""
import ast
from contextlib import nullcontext
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from evo_rlt.adapters.lerobot.embodiment import RecordingSession
from evo_rlt.adapters.lerobot.rebot import (
    RebotFollowerConfig, RebotLeaderConfig, RebotFollower, RebotLeader,
)
from evo_rlt.adapters.lerobot.rebot.dual_control import B601ArmRuntime, DualRebotControl, physical_to_action
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected, HomingLifecycle
from tests.rebot.test_control import MemorySession

ROOT = Path(__file__).resolve().parents[2]


def test_standard_lerobot_factories_construct_both_device_classes_without_io():
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.utils import make_teleoperator_from_config
    robot = make_robot_from_config(RebotFollowerConfig())
    leader = make_teleoperator_from_config(RebotLeaderConfig())
    assert isinstance(robot, RebotFollower) and isinstance(leader, RebotLeader)
    assert not robot.is_connected and not leader.is_connected
    assert len(robot.action_features) == len(leader.action_features) == 7
    assert leader.feedback_features == robot.action_features
    assert robot.robot_type == 'seeed_b601_rs_follower'
    assert robot._session is leader._session is None


def test_device_feedback_and_follower_action_have_distinct_honest_contracts():
    robot, leader = RebotFollower(RebotFollowerConfig()), RebotLeader(RebotLeaderConfig())
    memory = MemorySession()
    control = DualRebotControl(memory)
    control.send_policy_action(physical_to_action([0.]*7))
    control.last_update -= 1.
    # Bind the public devices to the same body, just as the composition factory does.
    from evo_rlt.adapters.lerobot.rebot.controller import PairController
    body = PairController.__new__(PairController)
    body.control = control
    body.session = NS(ready=True, closed=False)
    from evo_rlt.adapters.lerobot.rebot.policy_frame import PolicyFrame
    body.policy_frame = PolicyFrame()
    robot._session = leader._session = NS(controller=body)
    sent = leader.send_feedback(physical_to_action([1.]*7))
    assert sent == physical_to_action([1.]*7)
    assert memory.commands[-1]['follower']['physical'] == [0.]*7
    assert memory.commands[-1]['leader']['physical'] == [1.]*7
    control.last_update -= 1.
    robot.send_action(physical_to_action([.5]*7))
    assert memory.commands[-1]['leader']['physical'] == [1.]*7
    assert memory.commands[-1]['follower']['physical'] == [.5]*7


def test_framework_and_body_have_only_one_way_dependencies():
    framework = ROOT/'src/evo_rlt/adapters/lerobot/record'
    for file in framework.glob('*.py'):
        source = file.read_text()
        assert 'sft_homing' not in source and 'dual_rebot' not in source
        assert 'rebot_arm_102' not in source
    body = ROOT/'src/evo_rlt/adapters/lerobot/rebot'
    for file in body.glob('*.py'):
        tree = ast.parse(file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('evo_rlt.adapters.lerobot.record', 'evo_rlt.core'))
    # The user's original native lerobot-rollout bridge is a supported entry.
    # It may compose the current body, but must not restore the deleted second
    # hardware implementation or depend on the recording framework.
    bridge=ROOT/'src/evo_rlt/adapters/lerobot/sft_rollout.py'
    for node in ast.walk(ast.parse(bridge.read_text())):
        if isinstance(node,ast.ImportFrom):
            name=node.module or ''
            assert 'sft_homing' not in name
            assert not name.startswith(('evo_rlt.adapters.lerobot.record','evo_rlt.core'))
    assert not (ROOT/'src/evo_rlt/adapters/lerobot/sft_homing').exists()
    assert not (ROOT/'scripts/try_dual_rebot_teleop.py').exists()


def test_manual_suspension_survives_refactor_and_no_factory_can_bypass_it():
    from evo_rlt.adapters.lerobot.rebot.session import RebotSession
    for mode in ('trial', 'commissioned'):
        with pytest.raises(RuntimeError, match='suspended'):
            RebotSession(RebotFollowerConfig(), RebotLeaderConfig(), manual_mode=mode)
    inhibit_path = ROOT/'configs/hardware/b601_execution_inhibit.json'
    if not inhibit_path.is_file():
        pytest.skip('Lab-local b601_execution_inhibit.json not present in public overlay checkout')
    status = json.loads(inhibit_path.read_text())
    assert status['inhibited'] is True


def test_maintenance_home_scope_cannot_be_used_for_policy_or_mit_control(monkeypatch, tmp_path):
    from evo_rlt.adapters.lerobot.rebot import access
    config = tmp_path/'configs/hardware/b601_execution_inhibit.json'
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps(dict(inhibited=True, native_home_maintenance_allowed=True)))
    monkeypatch.setattr(access, 'PROJECT_ROOT', tmp_path)
    access.require_hardware_available('home')
    access.require_hardware_available('read_only')
    with pytest.raises(RuntimeError, match='inhibited'):
        access.require_hardware_available()
    robot = NS(_maintenance_home_only=True)
    with pytest.raises(CommandRejected, match='maintenance-home'):
        B601ArmRuntime(robot, 'leader')
    lifecycle = HomingLifecycle(robot, lambda *a, **k: None)
    with pytest.raises(CommandRejected, match='Maintenance scope'):
        lifecycle.send(lambda _: pytest.fail('external action escaped'), {})
    robot._sft_homing = True
    assert lifecycle.send(lambda _: 'native-home', {}) == 'native-home'


def test_home_preflight_checks_both_before_creating_any_owner(monkeypatch, tmp_path):
    from evo_rlt.adapters.lerobot.rebot import maintenance as mod
    calls = []
    monkeypatch.setattr(mod, 'require_hardware_available', lambda scope: calls.append(scope))
    monkeypatch.setattr(mod, 'control_locks', lambda: nullcontext(()))
    monkeypatch.setattr(mod, 'registration', lambda role: dict(role=role))
    def check(arm):
        calls.append(arm['role'])
        return dict(blockers=['pose invalid'] if arm['role']=='leader' else [])
    monkeypatch.setattr(mod, 'read_only_health', check)
    monkeypatch.setattr(mod, 'DualArmSession', lambda *a, **k: pytest.fail('owner created before admission'))
    with pytest.raises(RuntimeError, match='preflight rejected'):
        mod.native_home(tmp_path/'home')
    assert calls == ['home', 'follower', 'leader']


def test_stock_recording_session_uses_stock_factories_and_lifecycle(monkeypatch):
    from evo_rlt.adapters.lerobot.embodiment import make_recording_session
    from lerobot.robots import utils as robots
    from lerobot.teleoperators import utils as teleoperators
    calls = []
    def device(name):
        result = NS(is_connected=False)
        def connect(): result.is_connected=True; calls.append(name+'.connect')
        def disconnect(): result.is_connected=False; calls.append(name+'.disconnect')
        result.connect, result.disconnect = connect, disconnect
        return result
    robot, teleop = device('robot'), device('teleop')
    monkeypatch.setattr(robots, 'make_robot_from_config', lambda cfg: robot)
    monkeypatch.setattr(teleoperators, 'make_teleoperator_from_config', lambda cfg: teleop)
    session = make_recording_session(None, object(), object())
    assert type(session) is RecordingSession
    session.prepare(); session.enter_episode(); session.exit_episode(); session.quiesce()
    assert calls == ['robot.connect', 'teleop.connect']
    session.close()
    assert calls == ['robot.connect', 'teleop.connect', 'robot.disconnect', 'teleop.disconnect']
    assert session.policy_dispatcher is None and session.data_context() is None


def test_atomic_policy_dispatch_capability_is_hardware_neutral():
    from evo_rlt.adapters.lerobot.record.hil import PolicySyncDualArmExecutor
    sent = object()
    dispatcher = NS(send_action=lambda action: sent)
    robot = NS(send_action=lambda action: pytest.fail('duplicate follower send'))
    teleop = NS(send_feedback=lambda action: pytest.fail('duplicate leader send'))
    executor = PolicySyncDualArmExecutor(robot, teleop, dispatcher=dispatcher)
    assert executor._pool is None and executor.send_action({}) is sent
    executor.shutdown()


def test_resume_requires_identical_coordinate_and_identity_context(tmp_path):
    from evo_rlt.adapters.lerobot.embodiment import persist_data_context
    (tmp_path/'meta').mkdir()
    context = dict(state_dim=7, action_dim=7, zero='current', leader_uid='new')
    with pytest.raises(ValueError, match='unknown embodiment context'):
        persist_data_context(tmp_path, context, resume=True)
    persist_data_context(tmp_path, context, resume=False)
    persist_data_context(tmp_path, dict(context), resume=True)
    original = (tmp_path/'meta/embodiment_context.json').read_bytes()
    for changed in (dict(context, zero='old'), dict(context, leader_uid='old')):
        with pytest.raises(ValueError, match='different or unknown'):
            persist_data_context(tmp_path, changed, resume=True)
        assert (tmp_path/'meta/embodiment_context.json').read_bytes() == original
