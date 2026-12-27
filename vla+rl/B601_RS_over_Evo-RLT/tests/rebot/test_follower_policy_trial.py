"""Single-follower policy scope, with real runtime and coordinator guards."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import follower_policy_trial as mod
from evo_rlt.adapters.lerobot.rebot import dual_control,access
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,make_follower
from evo_rlt.adapters.lerobot.rebot.dual_session import ArmOwner
from tests.rebot.test_control import plant,MemorySession
from tests.rebot.test_leader import native_config


def configured():
    robot,state=plant();native_config(robot);robot.config.cameras={}
    return robot,state


def test_policy_permission_does_not_enable_production_or_manual(monkeypatch):
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=False))
    access.require_hardware_available('policy_trial')
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=True,reason='locked'))
    access.require_hardware_available('read_only')
    with pytest.raises(RuntimeError):access.require_hardware_available('policy_trial')
    with pytest.raises(RuntimeError):access.require_hardware_available('runtime')
    with pytest.raises(ValueError):make_follower(None,operation='policy_trial',registered_role='leader')
    with pytest.raises(CommandRejected):mod.owner_factory(NS(role='leader'),None,None)


def test_single_coordinator_rejects_leader_or_two_owners(tmp_path):
    factory=lambda *a:None
    f=ArmOwner('follower','can0',factory);l=ArmOwner('leader','can1',factory)
    mod.FollowerOwnerSession([f],project=tmp_path)
    for owners in ([l],[f,l]):
        with pytest.raises(ValueError):mod.FollowerOwnerSession(owners,project=tmp_path)


@pytest.mark.parametrize('axis,measured,target',[(0,6.,0.),(6,60.,0.),(6,0.,16.),(6,270.,0.)])
def test_task_allows_torque_limited_blocked_closing_but_retains_arm_and_opening_guards(axis,measured,target):
    bounds=np.array([[-145,145],[-1,170],[-1,200],[-80,90],[-90,90],[-130,130],[-1,270]])
    q=np.zeros(7);q[axis]=measured;p=np.zeros(7);p[axis]=target
    diff=mod.task_tracking(p,q,bounds)
    assert diff[axis]==pytest.approx(target-measured)


def test_scope_uses_native_packets_registered_ranges_and_timed_slew(monkeypatch):
    clock=[1.];monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0]))
    robot,_=configured();scope=mod.FollowerPolicyScope(robot,'follower')
    with pytest.raises(CommandRejected):scope.validate_target(np.zeros(7))
    scope.bind();clock[0]+=.1;q=np.zeros(7);q[6]=120.
    scope.validate_target(q)
    clock[0]=180.;q[6]=0.
    scope.validate_target(q)
    q_oob=np.zeros(7);q_oob[6]=271.
    with pytest.raises(CommandRejected,match='limits'):scope.validate_target(q_oob)
    with pytest.raises(CommandRejected):mod.FollowerPolicyScope(robot,'leader')


class OneMemory(MemorySession):
    def runtime_exchange(self,op,payloads=None):
        if op=='snapshot':
            import time
            return {'follower':dict(physical=self.poses['follower'].tolist(),
                commanded_physical=self.commands[-1]['follower']['physical'] if self.commands else [0.]*7,
                sampled_monotonic=time.monotonic(),health=dict(temperature_max=25.),limits=[[-180.,270.]]*7)}
        assert set(payloads)=={'follower'}
        return super().runtime_exchange(op,payloads)


def test_policy_sends_only_follower_and_manual_mode_cannot_be_enabled():
    pair=OneMemory();control=mod.FollowerPolicyControl(pair)
    control.send_policy_action(dual_control.physical_to_action(np.zeros(7)))
    control.send_policy_action(dual_control.physical_to_action(np.zeros(7)))
    assert set(pair.commands[-1])=={'follower'}
    with pytest.raises(CommandRejected):control.set_manual_control(True)
    with pytest.raises(CommandRejected):control.send_role_action('leader',{})


def test_preparation_creates_cameras_without_a_motor_owner(tmp_path):
    calls=[];camera=NS(connect=lambda:calls.append('camera'))
    controller=mod.FollowerPolicyController([],{'front':camera},tmp_path)
    controller.prepare()
    assert calls==['camera'] and controller.prepared and controller.session is None
    assert json.loads((tmp_path/'status.json').read_text())['phase']=='warming_policy'


def test_completion_holds_and_requires_fresh_clearance_before_home(tmp_path):
    calls=[]
    session=NS(ready=True,closed=False,runtime_exchange=lambda op,p=None:calls.append(op))
    controller=mod.FollowerPolicyController([],{},tmp_path);controller.session=session
    controller.control=NS(_guarded=lambda fn:fn(),_snapshots=lambda:dict(follower={}))
    controller._preview=lambda:calls.append('preview')
    try:
        controller.capture_for_home()
        assert calls==['capture_hold','preview'] and controller.return_authorized
    finally:controller.command_journal.close()


def follower_plant(spec,emit,stop):
    from tests.rebot.test_session import record_plant
    assert spec.role=='follower'
    robot=record_plant(spec,emit);original=robot.sft_home.feedback
    class Monitor:
        def refresh_disabled(self):
            q,health=original().refresh_disabled();return q,dict(health,temperature_max=25.)
    robot.sft_home.feedback=lambda:Monitor()
    return robot


def follower_runtime(robot,spec):return mod.FollowerPolicyRuntime(robot,spec.role)


def test_actual_single_owner_runs_native_prepare_commit_then_homes_without_any_leader(tmp_path,monkeypatch):
    monkeypatch.setattr(Path,'home',classmethod(lambda cls:tmp_path/'home'))
    owner=ArmOwner('follower','can0',follower_plant,runtime_factory=follower_runtime,factory_receives_stop=True)
    session=mod.FollowerOwnerSession([owner],project=tmp_path,output_dir=tmp_path/'trace')
    with session:
        control=mod.FollowerPolicyControl(session)
        control.send_policy_action(dual_control.physical_to_action(np.zeros(7)))
    assert set(session.processes)=={'follower'} and not (tmp_path/'trace/leader.jsonl').exists()
    rows=[json.loads(line) for line in (tmp_path/'trace/follower.jsonl').read_text().splitlines()]
    assert any(r['event']=='runtime_committed' for r in rows)
    assert any(r['event']=='home_verified' and r['reason']=='shutdown' for r in rows)
    assert rows[-1]['event']=='owner_closed' and rows[-1]['ok']


def test_plan_is_follower_only_no_gravity_identification(capsys):
    from evo_rlt.cli.rebot_policy_trial import main
    assert main([])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['active_roles']==['follower'] and plan['leader_enabled'] is False
    assert plan['gravity_calibration_required'] is plan['manual_enabled'] is plan['rl_enabled'] is False
