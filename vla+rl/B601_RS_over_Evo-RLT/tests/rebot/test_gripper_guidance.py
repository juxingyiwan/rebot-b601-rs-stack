"""Explicit empty-jaw guidance; fake motors and installed native packet checks."""
from types import SimpleNamespace as NS
import math
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import handoff_probe as probe
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from tests.rebot.test_handoff_probe import scoped_runtime,ScopedSender
from tests.rebot.test_formal_guidance import parameters,enter


class GripperSender(ScopedSender):
    def prepare(self,physical,**parameters):
        self.motor_kd=parameters.pop('gripper_motor_kd',1.5)
        super().prepare(physical,**parameters)
    def send(self):
        physical,kp,kd,tau=self.prepared
        self.history.append(dict(self.parameters))
        with self.robot._handoff_probe.command(dict(zip([j+'.pos' for j in JOINTS],physical/np.array([1,1,-1,-1,-1,1,6])))):
            for i,j in enumerate(JOINTS):
                packet=(0.,0.,0.,self.motor_kd,0.) if i==6 else (math.radians(physical[i]),0.,kp[i],kd[i],tau[i])
                self.robot.motors[j].send_mit(*packet)


def enabled_runtime(monkeypatch):
    rt,state,clock=scoped_runtime(monkeypatch)
    rt.robot._handoff_probe.gripper_guidance=True
    rt.robot._handoff_probe.bounds[6]=[-1.,270.]
    rt=probe.ProbeLeader(rt.robot,'leader',trial=parameters(),gravity=lambda q:np.zeros(6),sender_factory=GripperSender,gripper_guidance=True)
    enter(rt,clock)
    return rt,state,clock


@pytest.mark.parametrize('options',[{},dict(hand_guidance=True),dict(hand_guidance=True,start_at_zero=True),dict(hand_guidance=True,start_at_zero=True,free_range=True,cycles=2)])
def test_gripper_option_cannot_expand_other_entries(options):
    with pytest.raises(ValueError):probe.plan(gripper_guidance=True,**options)


@pytest.mark.parametrize('role',['leader','follower'])
def test_both_scopes_use_registered_gripper_motor_range(monkeypatch,role):
    rt,_,_=scoped_runtime(monkeypatch,role=role)
    scope=probe.HandoffScope(rt.robot,role)
    scope.bind(hand_guidance=True,start_at_zero=True,free_range=True,gripper_guidance=True)
    assert scope.bounds[6].tolist()==[-1.,270.]
    q=np.zeros(7);q[6]=270.01
    with pytest.raises(CommandRejected):scope.authorize(q,np.zeros(6),np.array(probe.KP),np.array(probe.KD))


def test_gripper_only_movement_starts_motion_clock_only_when_authorized():
    q=[0.]*6+[1.]
    old=probe.HandFollowTiming(0.,[0.]*7)
    new=probe.HandFollowTiming(0.,[0.]*7,gripper_guidance=True)
    assert old.check(1.,q) is None and old.motion_started is None
    assert new.check(1.,q) is None and new.motion_started==1.


def test_gripper_input_guard_preserves_default_hold_and_common_limits():
    b={r:[0.]*7 for r in ('leader','follower')};c=NS(manual_input_offset=np.zeros(7),last_target=np.zeros(7),limits=np.array([[-1,270]]*7))
    s={'leader':{'physical':[0.]*6+[30.]}}
    assert probe.hand_follow_guard(b,s,c,free_range=True) is not None
    assert probe.hand_follow_guard(b,s,c,free_range=True,gripper_guidance=True) is None
    s['leader']['physical'][6]=270.1
    assert 'range' in probe.hand_follow_guard(b,s,c,free_range=True,gripper_guidance=True)


def test_active_gripper_is_passive_then_release_restores_hold_without_closing(monkeypatch):
    rt,state,clock=enabled_runtime(monkeypatch)
    for n in range(1,31):
        state['physical'][6]=n*.3;clock[0]+=.03;rt.tick()
        assert rt.last_frame[0][6]==pytest.approx(n*.3)
        assert rt.sender.history[-1]['gripper_kp']==0.
        assert rt.sender.history[-1]['gripper_kd']==0.
        assert np.array_equal(rt.last_frame[2],probe.KP)
    assert rt.snapshot()['gripper_mode']=='passive_native_damping'
    target=state['physical'].copy()
    rt.prepare(epoch=rt.last_epoch+1,physical=target,mode='position');rt.commit(epoch=rt.last_epoch+1)
    assert rt.snapshot()['gripper_mode']=='native_hold'
    assert rt.release_gripper==pytest.approx(9.)
    assert rt.sender.history[-1]['gripper_kp']==12.
    assert rt.last_frame[0][6]==pytest.approx(9.)
    for _ in range(205):clock[0]+=.02;rt.tick()
    assert rt.snapshot()['position_ready'] and rt.target[6]==pytest.approx(9.)


def test_capture_never_releases_or_closes_open_gripper(monkeypatch):
    rt,state,clock=enabled_runtime(monkeypatch)
    for n in range(1,21):state['physical'][6]=n*.3;clock[0]+=.03;rt.tick()
    rt.capture_hold('operator stopped')
    assert rt.hold_gripper==pytest.approx(6.)
    assert rt.sender.history[-1]['gripper_kp']==12.
    assert rt.last_frame[0][6]==pytest.approx(6.)


def test_native_packet_of_passive_open_jaw_has_zero_active_torque():
    from tests.rebot.test_native_manual import native_plant,prepare
    robot,state,sender=native_plant();state['physical'][6]=30.
    prepare(sender,state['physical'],gripper_kp=0.,gripper_kd=0.)
    sender.send()
    assert state['calls'][-1][1]==(0,0,0,1.5,0.)
    assert robot.config.gripper_mit_kp==12.


@pytest.mark.parametrize('case',['raw','filtered'])
def test_fast_gripper_feedback_is_rejected_before_any_new_motor_send(monkeypatch,case):
    rt,state,clock=enabled_runtime(monkeypatch)
    sent=len(state['calls'])
    if case=='raw':state['physical'][6]=6.
    else:rt.velocity.filtered[6]=200.
    clock[0]+=.03
    rt.tick()
    assert rt.fault=='Gripper hand speed guard' and rt.hold is not None
    assert len(state['calls'])>sent  # brake/hold packets, never a torque-off
    assert rt.sender.history[-1]['gripper_kp']==12.
    assert rt.hold_gripper==state['physical'][6]



def test_cli_never_executes_gripper_trial_without_empty_jaw_confirmation():
    from evo_rlt.cli.rebot import main
    with pytest.raises(SystemExit) as error:
        main(['probe-handoff','--hand-guidance','--start-at-zero','--free-range','--gripper-guidance','--execute','--supported','--calibration-run','dummy'])
    assert error.value.code==2


def test_capture_between_parent_snapshot_and_prepare_keeps_both_protocol_and_opening(monkeypatch):
    rt,state,clock=enabled_runtime(monkeypatch)
    state['physical'][6]=61.;clock[0]+=.03;rt.tick()
    assert rt.hold is not None and 'speed guard' in rt.fault
    assert rt.hold_gripper==61. and rt.last_frame[0][6]==61.
    for epoch,mode in ((2,'manual'),(3,'position')):
        result=rt.prepare(epoch=epoch,physical=[0.]*7,mode=mode)
        assert result==dict(prepared=epoch,captured=True)
        rt.commit(epoch=epoch)
        assert rt.mode=='manual' and not rt.snapshot()['manual_ready']
        assert rt.last_frame[0][6]==61. and rt.hold is not None


@pytest.mark.parametrize('scoped',[False,True])
def test_installed_sender_lower_damping_is_scoped_and_passive_only(scoped):
    from tests.rebot.test_native_manual import native_plant,prepare
    robot,state,sender=native_plant();state['physical'][6]=30.
    if scoped:
        robot._handoff_probe=NS(passive_gripper=True,validate_prepared=lambda *a:None)
        prepare(sender,state['physical'],gripper_motor_kd=.3)
        sender.send()
        assert state['calls'][-1][1]==(0,0,0,.3,0.)
        assert robot.config.gripper_mit_kp==12.
    else:
        with pytest.raises(CommandRejected,match='scoped passive'):prepare(sender,state['physical'],gripper_motor_kd=.3)
        assert not state['calls']


def test_low_damping_cannot_be_combined_with_active_gripper_spring():
    from tests.rebot.test_native_manual import native_plant,prepare
    robot,state,sender=native_plant()
    robot._handoff_probe=NS(passive_gripper=True,validate_prepared=lambda *a:None)
    with pytest.raises(CommandRejected,match='scoped passive zero torque'):
        prepare(sender,gripper_kp=1.,gripper_motor_kd=.3)
    assert not state['calls']
