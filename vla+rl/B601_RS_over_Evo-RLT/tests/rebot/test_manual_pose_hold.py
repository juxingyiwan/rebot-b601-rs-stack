"""Quiet-pose holding under simulated observations and the installed native sender."""
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.manual_pose_hold import PoseHoldConfig,ManualPoseHold
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot import leader,dual_control
from tests.rebot.test_native_manual import native_plant
from tests.rebot.test_leader import parameters,history


def test_quiet_dwell_captures_current_pose_and_motion_releases_without_old_target():
    h=ManualPoseHold(PoseHoldConfig(enabled=True));q=np.arange(7,dtype=float);v=np.zeros(7);h.begin(q)
    for t in np.arange(0.,.35,.05):result=h.command(q,v,float(t),active=True)
    assert h.state=='HOLD';np.testing.assert_array_equal(result,q)
    moved=q.copy();moved[1]+=.05;moved[6]+=1.
    result=h.command(moved,v,.36,active=True)
    np.testing.assert_array_equal(result[:6],q[:6]);assert result[6]==moved[6]
    v[1]=2.01
    np.testing.assert_array_equal(h.command(moved,v,.4,active=True),moved)
    assert h.state=='FOLLOW' and h.target is None
    v[:]=0
    for t in np.arange(.45,.86,.05):result=h.command(moved,v,float(t),active=True)
    assert h.state=='HOLD';np.testing.assert_array_equal(result,moved)


def test_entry_hold_is_immediate_during_gain_transition_and_reset_discards_old_pose():
    h=ManualPoseHold(PoseHoldConfig(enabled=True));q=np.zeros(7);v=np.zeros(7)
    h.command(q,v,0.,active=False)
    assert h.state=='STARTUP' and h.target is None  # prepare preview cannot capture an old pose
    entry=q.copy();entry[1]=2.;h.begin(entry)
    drift=entry.copy();drift[1]+=.05
    for t in np.arange(0.,1.,.05):
        result=h.command(drift,v,float(t),active=False)
        np.testing.assert_array_equal(result[:6],entry[:6])
    assert h.state=='HOLD' and h.capture_reason=='entry'
    v[1]=2.01
    np.testing.assert_array_equal(h.command(drift,v,1.,active=False)[:6],entry[:6])
    assert h.state=='HOLD'  # startup settling must not release the entry target
    np.testing.assert_array_equal(h.command(drift,v,1.05,active=True)[:6],entry[:6])
    assert h.state=='HOLD' and not h.release_armed
    v[:]=0
    for t in np.arange(1.1,1.46,.05):h.command(drift,v,float(t),active=True)
    v[1]=2.01
    np.testing.assert_array_equal(h.command(drift,v,1.5,active=True),drift)
    assert h.state=='FOLLOW'
    h.reset();assert h.target is None and h.last_time is None
    new=entry+1.;h.begin(new);np.testing.assert_array_equal(h.target,new[:6])


@pytest.mark.parametrize('key,value',[('enabled','true'),('quiet_speed_deg_s',0.),('quiet_speed_deg_s',3.),
    ('release_speed_deg_s',float('nan')),('release_speed_deg_s',True),('settle_seconds',0.),('settle_seconds',3.)])
def test_bad_configuration_is_rejected(key,value):
    with pytest.raises(ValueError):PoseHoldConfig.from_dict(dict(enabled=True,**{key:value}) if key!='enabled' else {'enabled':value})


@pytest.mark.parametrize('gap',[-.01,.251])
def test_time_errors_cannot_be_treated_as_release(gap):
    h=ManualPoseHold(PoseHoldConfig(enabled=True));h.begin(np.zeros(7));h.command(np.zeros(7),np.zeros(7),1.,active=True)
    with pytest.raises(CommandRejected):h.command(np.zeros(7),np.zeros(7),1.+gap,active=True)


def test_pose_hold_cannot_be_enabled_with_zero_arm_stiffness():
    data=parameters();data['pose_hold']={'enabled':True}
    with pytest.raises(ValueError,match='positive native manual Kp'):dual_control.ManualProfile.from_dict(data)


def test_hold_and_resume_use_native_packets_stay_manual_and_keep_homing_configuration(monkeypatch):
    clock=[1.];now=NS(monotonic=lambda:clock[0]);monkeypatch.setattr(leader,'time',now);monkeypatch.setattr(dual_control,'time',now)
    robot,state,_=native_plant();original=deepcopy(vars(robot.config));data=parameters()
    data.update(manual_kp=[15.]*6,damping=[2.5]*6+[1.5],pose_hold={'enabled':True})
    rt=leader.LeaderRuntime(robot,'leader',trial=data,gravity=lambda q:np.full(6,.5))
    history(rt,clock);rt.prepare(epoch=1,physical=[0.]*7,mode='manual');clock[0]+=.001;rt.commit(epoch=1)
    for _ in range(135):clock[0]+=.02;rt.tick()
    assert rt.ready_announced and rt.pose_hold.state=='HOLD' and rt.mode=='manual'
    assert rt.pose_hold.capture_reason=='entry'
    captured=rt.pose_hold.target.copy();state['physical'][1]=.05;clock[0]+=.02;rt.tick()
    packet=state['calls'][-6][1];assert packet[0]==pytest.approx(np.deg2rad(captured[1]))
    assert packet[2:]==pytest.approx((150.,10.,.5))
    state['physical'][1]=.35;clock[0]+=.02;rt.tick()
    assert rt.pose_hold.state=='FOLLOW' and rt.mode=='manual'
    assert state['calls'][-6][1][0]==pytest.approx(np.deg2rad(.35))
    assert vars(robot.config)==original
    clock[0]+=.02;rt.prepare(epoch=2,physical=state['physical'],mode='position');clock[0]+=.001;rt.commit(epoch=2)
    assert rt.release_started is not None and rt.pose_hold.target is None
    for _ in range(110):clock[0]+=.02;rt.tick()
    assert rt.release_started is None and rt.last_manual_target is None
    assert vars(robot.config)==original


def test_recoil_after_capture_cannot_immediately_release_its_own_target():
    h=ManualPoseHold(PoseHoldConfig(enabled=True));q=np.zeros(7);h.begin(q)
    # A freshly captured target remains fixed even if settling exceeds the
    # speed release threshold; quiet rearming must happen first.
    v=np.zeros(7);v[2]=-3.
    for i in range(40):
        moved=q.copy();moved[2]=-.02*i
        np.testing.assert_array_equal(h.command(moved,v,i*.02,active=True)[:6],q[:6])
    assert h.state=='HOLD' and not h.release_armed


def test_load_bearing_pd_effort_blocks_release_and_preserves_native_hold(monkeypatch):
    clock=[1.];now=NS(monotonic=lambda:clock[0]);monkeypatch.setattr(leader,'time',now);monkeypatch.setattr(dual_control,'time',now)
    robot,state,_=native_plant();original=deepcopy(vars(robot.config));data=parameters()
    data.update(manual_kp=[15.]*6,damping=[2.5]*6+[1.5],pose_hold={'enabled':True})
    rt=leader.LeaderRuntime(robot,'leader',trial=data,gravity=lambda q:np.full(6,.5))
    history(rt,clock);rt.prepare(epoch=1,physical=[0.]*7,mode='manual');clock[0]+=.001;rt.commit(epoch=1)
    for _ in range(135):clock[0]+=.02;rt.tick()
    state['physical'][1]=1.5;clock[0]+=.02;rt.tick()
    assert rt.pose_hold.state=='HOLD' and not rt.hold_release_allowed and not rt.pose_hold.release_armed
    assert rt.last_hold_pd_nm[1]==pytest.approx(-150*np.deg2rad(1.5))
    assert state['calls'][-6][1][2:]==pytest.approx((150.,10.,.5))
    assert vars(robot.config)==original


def test_native_hold_supports_a_simulated_constant_load_without_velocity_self_release():
    h=ManualPoseHold(PoseHoldConfig(enabled=True));h.begin(np.zeros(7))
    angle=velocity=0.;q=np.zeros(7);v=np.zeros(7)
    for i in range(4000):
        if i%20==0:
            q[2]=np.rad2deg(angle);v[2]=np.rad2deg(velocity)
            command=h.command(q,v,i*.001,active=bool(i>=2000),
                              allow_release=bool(abs(150*angle)<=1.))
            assert h.state=='HOLD' and command[2]==0.
        # Motor-native PD dynamics with 7Nm load and no feedforward. This
        # checks loss-of-support behavior, not physical gravity validation.
        acceleration=(-150*angle-10*velocity-7.)/.15
        velocity+=acceleration*.001;angle+=velocity*.001
    assert np.rad2deg(angle)==pytest.approx(-np.rad2deg(7./150),abs=.001)
    assert abs(np.rad2deg(velocity))<.001
