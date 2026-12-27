"""Control-layer commissioning checks; fake motors, actual lifecycle owners.

Each spawned owner inherits the existing seccomp/device isolation fixture.
The numeric torque profiles below belong ONLY to the simulated plant.
"""
import math
from contextlib import nullcontext
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.dual_control import (
    B601ArmRuntime, DualRebotControl, ManualProfile, KEYS, SCALE,
    action_to_physical, physical_to_action,
)
from evo_rlt.adapters.lerobot.rebot.dual_session import ArmOwner, DualArmSession, PairStopped
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_owner_session import simulated_arm, rows, eventually, assert_parked


@pytest.fixture(autouse=True)
def isolated_locks(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path/'home'))


def profile():
    return ManualProfile((1.,)*7, (2.,)*7)  # simulated plant only


def plant():
    state = dict(physical=np.zeros(7), calls=[], fail=False)
    robot = NS(config=NS(joint_directions=dict(zip(JOINTS, SCALE)),
                        joint_limits={j:(-180., 270.) for j in JOINTS}), motor_names=list(JOINTS))
    robot.sft_home = NS(ready=True, closed=False, policy_blocked=False, failure=None,
        emit=lambda *a, **kw: None,
        feedback=lambda: NS(refresh_disabled=lambda: (state['physical'].copy(), {})))
    def send(action):
        state['calls'].append(('position', action_to_physical(action)))
    robot.send_action = send
    robot.motors = {j:NS(send_mit=lambda *args,j=j: state['calls'].append((j, args)),
                         get_state=lambda i=i: NS(pos=math.radians(state['physical'][i]), vel=.1))
                    for i,j in enumerate(JOINTS)}
    return robot, state


def test_mapping_uses_physical_angles_not_raw_action_values():
    physical = np.array([10, 20, 30, 40, 50, 60, 180.])
    action = physical_to_action(physical)
    assert list(action.values()) == [10, 20, -30, -40, -50, 60, 30]
    np.testing.assert_array_equal(action_to_physical(action), physical)


@pytest.mark.parametrize('bad', [[0.]*6, [0.]*8, [float('nan')]*7, [float('inf')]*7])
def test_invalid_joint_vectors_rejected(bad):
    with pytest.raises(ValueError):physical_to_action(bad)


@pytest.mark.parametrize('change', ['missing', 'extra', 'boolean', 'string'])
def test_invalid_action_schema_rejected(change):
    action = physical_to_action(np.zeros(7))
    if change == 'missing':action.pop(KEYS[-1])
    if change == 'extra':action['wrong.pos'] = 0
    if change == 'boolean':action[KEYS[0]] = True
    if change == 'string':action[KEYS[0]] = '0'
    with pytest.raises(ValueError):action_to_physical(action)










def test_profile_and_thread_and_lifecycle_guards():
    robot, state = plant()
    with pytest.raises(ValueError):ManualProfile((0.,)*7, (1.,)*7)
    with pytest.raises(ValueError):B601ArmRuntime(robot, 'follower', manual_profile=profile())
    runtime = B601ArmRuntime(robot, 'leader')
    with pytest.raises(CommandRejected):runtime.prepare(epoch=1, physical=[0.]*7, mode='manual')
    errors = []
    def thread_send():
        try:runtime.tick()
        except CommandRejected as exc:errors.append(exc)
    t=threading.Thread(target=thread_send);t.start();t.join()
    assert len(errors)==1
    robot.sft_home.policy_blocked=True
    with pytest.raises(CommandRejected):runtime.tick()
    assert not state['calls']


def test_stale_epoch_and_unprepared_commit_rejected():
    robot, _ = plant();runtime = B601ArmRuntime(robot, 'follower')
    with pytest.raises(CommandRejected):runtime.commit(epoch=1)
    runtime.prepare(epoch=1, physical=[0.]*7, mode='position')
    with pytest.raises(CommandRejected):runtime.prepare(epoch=2, physical=[0.]*7, mode='position')
    runtime.commit(epoch=1)
    with pytest.raises(CommandRejected):runtime.prepare(epoch=1, physical=[0.]*7, mode='position')


@pytest.mark.parametrize('joint,value', [(0,6.), (6,16.)])
def test_excessive_tracking_error_rejected_before_preparing_or_sending(joint,value):
    robot,state=plant();runtime=B601ArmRuntime(robot,'follower')
    target=np.zeros(7);target[joint]=value
    with pytest.raises(CommandRejected,match='tracking'):
        runtime.prepare(epoch=1,physical=target,mode='position')
    assert runtime.pending is None and state['calls']==[]


def test_manual_profile_cannot_change_via_mutable_input():
    caps=[1.]*7;p=ManualProfile([1.]*7,caps);caps[0]=1000.
    assert p.feedforward_caps[0]==1.


class MemorySession:
    """Deterministic parent-side fixture, no hardware factory."""
    def __init__(self):
        self.poses = {r: np.zeros(7) for r in ('leader','follower')}
        self.stopped=False;self.pending={};self.commands=[];self.stale=False;self.bad_ack=False
    def request_stop(self):self.stopped=True
    def runtime_exchange(self, operation, payloads=None):
        if operation=='snapshot':
            return {r:dict(physical=p.tolist(),commanded_physical=(self.commands[-1][r]['physical'] if self.commands else p.tolist()),sampled_monotonic=time.monotonic()-(1 if self.stale else 0),
                manual_ready=True,position_ready=True,runtime_mode='follower_position',
                limits=[[-145,145],[-1,170],[-1,200],[-80,90],[-90,90],[-130,130],[-1,270]])
                    for r,p in self.poses.items()}
        if operation=='prepare':
            self.pending=payloads
            return {r:dict(prepared=-1 if self.bad_ack else p['epoch']) for r,p in payloads.items()}
        if operation=='commit':
            self.commands.append(self.pending)
            for r,p in self.pending.items():
                if p['mode']=='position':self.poses[r]=np.array(p['physical'])
            return {r:dict(committed=p['epoch'],applied_monotonic=time.monotonic()) for r,p in payloads.items()}


def test_identical_policy_targets_and_rate_bound_even_after_long_stall():
    pair=MemorySession();ctl=DualRebotControl(pair)
    ctl.send_policy_action(physical_to_action([0.]*7));ctl.last_update-=20
    sent=ctl.send_policy_action(physical_to_action([10.]*7))
    assert pair.commands[-1]['leader']['physical']==pair.commands[-1]['follower']['physical']
    np.testing.assert_allclose(action_to_physical(sent),np.ones(7))
    assert ctl.last_dispatch['skew_s']>=0


def test_manual_mapping_common_limits_release_never_replays_previous_target():
    pair=MemorySession();ctl=DualRebotControl(pair)
    ctl.set_manual_control(True)
    pair.poses['leader']=np.array([.5,-2.,-.5,.5,.5,.5,1.])
    ctl.last_update-=1
    action=ctl.get_action();ctl.send_manual_action(action)
    target=pair.commands[-1]['follower']['physical']
    assert target[1]==-1. and target[2]==-.5
    assert pair.commands[-1]['leader']['mode']=='manual'
    ctl.set_manual_control(False)
    assert ctl.mode=='position'
    assert pair.commands[-1]['leader']['physical']==pair.commands[-1]['follower']['physical']==target


def test_release_waits_for_position_controller_ready_before_reporting_success(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot import dual_control as mod
    clock=[1.]
    monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt)))
    monkeypatch.setattr(__import__('sys').modules[__name__], 'time', NS(monotonic=lambda:clock[0]))
    pair=MemorySession();events=[];ctl=DualRebotControl(pair,event=lambda kind,**fields:events.append(dict(event=kind,**fields)))
    ctl.set_manual_control(True);events.clear();original=pair.runtime_exchange;checks=[]
    def delayed_ready(operation,payloads=None):
        result=original(operation,payloads)
        if operation=='snapshot' and pair.commands[-1]['leader']['mode']=='position':
            ready=len(checks)>=2;checks.append(ready)
            result['leader'].update(position_ready=ready,
                runtime_mode='follower_position' if ready else 'follower_position_transition_out')
        return result
    pair.runtime_exchange=delayed_ready
    ctl.set_manual_control(False)
    assert checks==[False,False,True]
    assert [e['event'] for e in events][-1]=='manual_released'
    assert [e['position_ready'] for e in events if e['event']=='position_transition_sample']==checks


@pytest.mark.parametrize(('joint','delta'),[(0,2.01),(6,5.01)])
def test_default_handoff_alignment_matches_pose_acceptance_bounds(joint,delta):
    pair=MemorySession();pair.poses['leader'][joint]=delta;ctl=DualRebotControl(pair)
    with pytest.raises(CommandRejected,match=JOINTS[joint]):
        ctl.send_policy_action(physical_to_action([0.]*7))
    assert pair.stopped and not pair.commands


@pytest.mark.parametrize('max_speed',[20.,40.])
def test_manual_rate_budget_includes_transport_and_limits_only_when_sending(monkeypatch,max_speed):
    from evo_rlt.adapters.lerobot.rebot import dual_control as mod
    clock=[1.]
    monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0]))
    # MemorySession uses its own clock only for read-only feedback timestamps.
    monkeypatch.setattr(__import__('sys').modules[__name__], 'time', NS(monotonic=lambda:clock[0]))
    pair=MemorySession();ctl=DualRebotControl(pair,max_speed_deg_s=max_speed)
    ctl.set_manual_control(True)
    original=pair.runtime_exchange
    def delayed(operation,payloads=None):
        if operation in ('prepare','commit'):clock[0]+=.01
        return original(operation,payloads)
    pair.runtime_exchange=delayed
    ctl.last_update=clock[0]
    pair.poses['leader'][0]=10.
    # First read is early, send is later: reading must not freeze a tiny step.
    clock[0]+=.005
    assert action_to_physical(ctl.get_action())[0]==10.
    clock[0]+=.025
    first=ctl.send_manual_action(physical_to_action([10.]+[0.]*6))
    assert action_to_physical(first)[0]==pytest.approx(.03*max_speed)
    assert clock[0]==pytest.approx(1.05)
    # 20 ms IPC + 30 ms loop = 50 ms; use the selected speed for that budget.
    clock[0]+=.03
    second=ctl.send_manual_action(physical_to_action([10.]+[0.]*6))
    assert action_to_physical(second)[0]==pytest.approx(.08*max_speed)
    # A long gap still cannot create a large catch-up jump.
    clock[0]+=10.
    third=ctl.send_manual_action(physical_to_action([100.]+[0.]*6))
    assert action_to_physical(third)[0]==pytest.approx(.13*max_speed)


def test_failed_manual_dispatch_does_not_advance_time_budget():
    pair=MemorySession();ctl=DualRebotControl(pair);ctl.set_manual_control(True)
    previous=ctl.last_update
    original=pair.runtime_exchange
    def failed(operation,payloads=None):
        if operation=='commit':raise RuntimeError('commit failed')
        return original(operation,payloads)
    pair.runtime_exchange=failed
    with pytest.raises(RuntimeError,match='commit failed'):
        ctl.send_manual_action(physical_to_action([0.]*7))
    assert ctl.last_update==previous and pair.stopped


@pytest.mark.parametrize('fault', ['misaligned', 'stale', 'bad_ack', 'policy_during_manual'])
def test_parent_validation_requests_shared_stop(fault):
    pair=MemorySession();ctl=DualRebotControl(pair)
    if fault=='misaligned':pair.poses['leader'][0]=50
    if fault=='stale':pair.stale=True
    if fault=='bad_ack':pair.bad_ack=True
    if fault=='policy_during_manual':ctl.set_manual_control(True)
    with pytest.raises(CommandRejected):
        ctl.send_policy_action(physical_to_action([0.]*7))
    assert pair.stopped


@pytest.mark.parametrize('operation', ['enter', 'manual_action', 'release'])
def test_manual_journal_never_reports_success_on_failed_dual_commit(operation):
    pair = MemorySession(); events = []
    ctl = DualRebotControl(pair, event=lambda kind, **fields: events.append(dict(event=kind, **fields)))
    if operation != 'enter':
        ctl.set_manual_control(True)
    events.clear()
    original = pair.runtime_exchange
    def fail_commit(command, payloads=None):
        if command == 'commit':
            raise RuntimeError('lost owner acknowledgement')
        return original(command, payloads)
    pair.runtime_exchange = fail_commit
    with pytest.raises(RuntimeError, match='lost owner'):
        if operation == 'manual_action':
            ctl.send_manual_action(physical_to_action([0.]*7))
        else:
            ctl.set_manual_control(operation == 'enter')
    assert pair.stopped
    assert not any(e['event'] in ('manual_entered', 'manual_released', 'manual_applied') for e in events)


def test_manual_journal_write_failure_requests_both_owners_stop():
    pair = MemorySession()
    def failed_journal(*args, **kwargs):
        raise OSError('disk full')
    ctl = DualRebotControl(pair, event=failed_journal)
    with pytest.raises(OSError, match='disk full'):
        ctl.set_manual_control(True)
    assert pair.stopped and not pair.commands


def control_plant(spec, emit):
    robot=simulated_arm(spec,emit)  # kernel-denies CAN before lifecycle import
    physical=np.zeros(7)
    old_home=robot.sft_home.home_impl
    def home(*args,**kw):
        old_home(*args,**kw);physical[:]=0
    robot.sft_home.home_impl=home
    old_connect=robot.connect
    def connect():
        old_connect()
        monitor=robot.sft_home.feedback()
        old_refresh=monitor.refresh_disabled
        def refresh():
            old_refresh();return physical.copy(),{}
        monitor.refresh_disabled=refresh
        for i,j in enumerate(JOINTS):
            robot.motors[j].send_mit=lambda *a,j=j:emit('sim_manual_mit',joint=j,command=a)
            robot.motors[j].get_state=lambda i=i:NS(pos=math.radians(physical[i]),vel=0.)
        from evo_rlt.adapters.lerobot.rebot.lifecycle import ReleaseGuard
        robot.motors={j:ReleaseGuard(m,robot.sft_home) for j,m in robot.motors.items()}
    robot.connect=connect
    def action(a):
        def send(_):
            physical[:]=action_to_physical(a)
            emit('sim_position',physical=physical.tolist())
        return robot.sft_home.send(send,a)
    robot.send_action=action
    return robot


class SimulatedManualRuntime(B601ArmRuntime):
    """Transport/lifecycle fixture only; no physical torque model."""
    def _manual_commands(self, measured):
        if self.role != 'leader' or self.profile is None:
            raise CommandRejected('Simulated manual profile missing')
        self._validate_target(measured)

    def _send_manual(self, measured):
        self._manual_commands(measured)
        for joint, value in zip(JOINTS, measured):
            self.robot.motors[joint].send_mit(math.radians(value),0.,0.,1.,0.)


def runtime_factory(robot,spec):
    return SimulatedManualRuntime(robot,spec.role,
        manual_profile=profile() if spec.role=='leader' else None,
        gravity=lambda _:np.ones(6)*.1)


def runtime_session(tmp_path, *, timeout=3., leader_options=None):
    specs=[ArmOwner(r,port,control_plant,dict(command_timeout_s=timeout,**(leader_options or {} if r=='leader' else {})),runtime_factory)
           for r,port in [('follower','can0'),('leader','can1')]]
    return DualArmSession(specs, project=tmp_path/'project',output_dir=tmp_path/'trace')


def test_spawned_runtime_policy_manual_reset_preserves_actual_lifecycle(tmp_path):
    pair=runtime_session(tmp_path)
    with pair:
        ctl=DualRebotControl(pair)
        ctl.send_policy_action(physical_to_action([0.]*7))
        ctl.set_manual_control(True)
        ctl.send_manual_action(ctl.get_action())
        ctl.reset()
        assert ctl.mode=='position'
        ctl.send_policy_action(physical_to_action([0.]*7))
    for role in ('follower','leader'):
        trace=rows(pair.output_dir,role)
        assert_parked(trace)
        assert next(r for r in trace if r['event']=='isolation')['CAN_socket_probe']=='EPERM'
        if role=='leader':assert any(r['event']=='sim_manual_mit' for r in trace)
        else:assert not any(r['event']=='sim_manual_mit' for r in trace)
        assert any(r['event']=='home_verified' and r['reason']=='reset' for r in trace)


@pytest.mark.parametrize('stop',['watchdog','cancel',signal.SIGINT,signal.SIGTERM])
def test_manual_control_exits_home_before_release(tmp_path,stop):
    import os
    pair=runtime_session(tmp_path,timeout=.5)
    with pytest.raises(PairStopped, match='heartbeat') if stop=='watchdog' else nullcontext():
      with pair:
        ctl=DualRebotControl(pair);ctl.set_manual_control(True)
        if stop=='watchdog':
            eventually(lambda:pair.stop.is_set())
        elif stop=='cancel':pair.request_stop()
        else:os.kill(os.getpid(),stop)
    for role in ('follower','leader'):
        trace=rows(pair.output_dir,role)
        home=next(r['time'] for r in trace if r['event']=='home_verified' and r['reason']=='shutdown')
        disabled=[r['time'] for r in trace if r['event']=='sim_disable']
        assert len(disabled)==7 and home<min(disabled)
        assert not any(r['event']=='emergency_release' for r in trace)
        assert trace[-1]['event']=='owner_closed'


def test_runtime_unknown_operation_stops_both(tmp_path):
    pair=runtime_session(tmp_path)
    with pair:
        with pytest.raises(ValueError):pair.runtime_exchange('disable')
    for role in ('follower','leader'):assert_parked(rows(pair.output_dir,role))


def test_manual_home_failure_preserves_hold_and_peer_can_park(tmp_path):
    release=tmp_path/'injected_hardware_fault'
    pair=runtime_session(tmp_path,leader_options=dict(fail_home='reset',hardware_fault_file=str(release)))
    observations=[]
    pair.open();ctl=DualRebotControl(pair);ctl.set_manual_control(True)
    def observer():
        try:
            eventually(lambda:any(r['event']=='fault_holding' for r in rows(pair.output_dir,'leader')))
            eventually(lambda:any(r['event']=='owner_closed' for r in rows(pair.output_dir,'follower')))
            observations.append(not any(r['event']=='sim_disable' for r in rows(pair.output_dir,'leader')))
            observations.append(pair.processes['leader'].is_alive())
            trace=rows(pair.output_dir,'leader')
            hold_index=next(i for i,r in enumerate(trace) if r['event']=='fault_hold_requested')
            observations.append(any(r['event']=='sim_position' for r in trace[hold_index:]))
            observations.append(not any(r['event']=='sim_manual_mit' for r in trace[hold_index:]))
        finally:release.touch()
    watcher=threading.Thread(target=observer);watcher.start()
    with pytest.raises(PairStopped):ctl.reset()
    watcher.join()
    assert observations==[True]*4
    assert_parked(rows(pair.output_dir,'follower'))


def native_gravity_factory(robot,spec):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig
    from evo_rlt.adapters.lerobot.rebot.dual_control import DriverGravity
    robot.config.gravity_urdf_path=SeeedB601RSFollowerConfig(port=spec.interface).gravity_urdf_path
    robot.motor_names=list(JOINTS)
    from evo_rlt.adapters.lerobot.rebot.gravity_reference import GravityFrame
    # Explicit identity is a mathematical fixture, not a commissioned arm.
    gravity=DriverGravity(robot,frame=GravityFrame((1.,)*6,(0.,)*6))
    physical=np.array([10.,30.,60.,15.,-20.,30.,0.])
    native=NS(config=robot.config,_gravity_pairing=dict(zip(JOINTS[:6],gravity.indices)),
        motors={j:NS(get_state=lambda i=i:NS(pos=math.radians(physical[i]))) for i,j in enumerate(JOINTS)})
    expected=SeeedB601RSFollower._gravity_feedforward(native)
    np.testing.assert_allclose(gravity(physical),[expected[j] for j in JOINTS[:6]],atol=1e-12)
    robot.sft_home.emit('native_gravity_checked',torque=gravity(physical).tolist())
    return SimulatedManualRuntime(robot,spec.role,
        manual_profile=ManualProfile((1.,)*7,(100.,)*7) if spec.role=='leader' else None,
        gravity=gravity)


def test_actual_driver_gravity_matches_fresh_pose_mapping_under_kernel_isolation(tmp_path):
    import importlib.util
    if importlib.util.find_spec('lerobot_robot_seeed_b601') is None:pytest.skip('Native B601 driver not installed')
    specs=[ArmOwner(r,port,control_plant,{},native_gravity_factory)
           for r,port in [('follower','can0'),('leader','can1')]]
    pair=DualArmSession(specs,project=tmp_path/'project',output_dir=tmp_path/'trace')
    with pair:
        ctl=DualRebotControl(pair);ctl.set_manual_control(True);ctl.set_manual_control(False)
    for role in ('follower','leader'):
        trace=rows(pair.output_dir,role)
        assert any(r['event']=='native_gravity_checked' for r in trace)
        assert_parked(trace)
@pytest.mark.parametrize('joint', range(7))
@pytest.mark.parametrize('side', ['lower','upper'])
def test_policy_projection_preserves_common_bounds_and_rate_limit(joint, side):
    pair=MemorySession();events=[]
    ctl=DualRebotControl(pair,event=lambda kind,**fields:events.append(dict(event=kind,**fields)))
    lower=np.array([-145,-1,-1,-80,-90,-130,-1.])
    upper=np.array([145,170,200,90,90,130,270.])
    limit=lower[joint] if side=='lower' else upper[joint]
    sign=-1 if side=='lower' else 1
    start=np.zeros(7);start[joint]=limit-sign*.5
    pair.poses={role:start.copy() for role in ('leader','follower')}
    desired=start.copy();desired[joint]=limit+sign*2.
    ctl.send_policy_action(physical_to_action(desired))
    ctl.last_update-=1
    sent=action_to_physical(ctl.send_policy_action(physical_to_action(desired)))
    assert not pair.stopped
    assert np.all(sent>=lower) and np.all(sent<=upper)
    assert sent[joint]==pytest.approx(limit)
    assert np.max(np.abs(sent-start))<=1.
    assert pair.commands[-1]['leader']['physical']==pair.commands[-1]['follower']['physical']
    clip=[e for e in events if e['event']=='policy_target_clipped'][-1]
    assert clip['clipped_joints']==[dict(joint=JOINTS[joint],requested_deg=desired[joint],
                                       bounded_deg=limit,excess_deg=sign*2.)]
    assert clip['requested_action']==physical_to_action(desired)
    np.testing.assert_allclose(clip['limited_physical_deg'],sent)


@pytest.mark.parametrize('bad', [float('nan'),float('inf'),-float('inf')])
def test_policy_projection_never_accepts_nonfinite_input(bad):
    pair=MemorySession();ctl=DualRebotControl(pair)
    action=dict.fromkeys(KEYS,0.);action[KEYS[-1]]=bad
    with pytest.raises(ValueError,match='finite'):ctl.send_policy_action(action)
    assert pair.stopped and not pair.commands


def test_policy_projection_is_before_speed_limit_and_does_not_compound_gripper_scale():
    pair=MemorySession();ctl=DualRebotControl(pair)
    pair.poses={r:np.array([0,0,0,0,0,0,269.5]) for r in ('leader','follower')}
    action=dict.fromkeys(KEYS,0.);action[KEYS[-1]]=46.  # 276 motor deg, clips to 270.
    ctl.send_policy_action(action);ctl.last_update-=1
    sent=ctl.send_policy_action(action)
    assert sent[KEYS[-1]]==45.
    assert pair.commands[-1]['leader']['physical'][-1]==270.
    assert pair.commands[-1]['follower']['physical'][-1]==270.
