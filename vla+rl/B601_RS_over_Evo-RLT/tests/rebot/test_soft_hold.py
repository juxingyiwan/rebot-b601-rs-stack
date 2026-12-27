"""Static low-stiffness admission, native packet ownership and honest grades."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json,math
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import soft_hold as m,load_hold
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,ReleaseGuard
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from tests.rebot.test_position_probe import body


def baseline():
    ref=np.array(load_hold.load_plan()['reference']);error=np.array([0.,.6,2.8,2.1,0.,0.,0.])
    pd=np.asarray(KP)*np.deg2rad(error[:6]);g=np.array([0.,1.5,6.5,2.,0.,0.])
    return [dict(elapsed_s=float(t),physical_deg=(ref-error).tolist(),feedforward_nm=[0.]*6,
        estimated_pd_hold_nm=pd.tolist(),native_gravity_prediction_nm=g.tolist(),
        native_reported_torque_nm=[0.,2.,8.,2.,0.,0.,0.]) for t in np.arange(35.,38.,.05)]


def qualified():
    rows=baseline();s=m.State();s.observe(rows,38.,rows[-1]['physical_deg'])
    ref=np.array(load_hold.load_plan()['reference']);q=ref.copy();q[1:4]-=.05
    for t in np.arange(m.FADE_START-2.,m.FADE_START,.05):
        rows.append(dict(elapsed_s=float(t),physical_deg=q.tolist(),estimated_pd_hold_nm=(np.array(KP)*np.deg2rad(ref[:6]-q[:6])).tolist()))
    s.observe(rows,m.FADE_START,q);return s,rows,q


def test_route_is_same_low_demonstration_and_gain_changes_are_continuous():
    last=None
    for t in np.linspace(0,m.DURATION_S,int(m.DURATION_S*100)+1):
        q,axis,f,phase,a=m.recipe(float(t));load_hold.validate_target(q)
        assert 0<=a<=1 and 0<=f<=1.1
        kp=(1-a)*np.array(KP)+a*m.LOW_KP
        assert np.min(kp)>=15
        if last is not None:assert np.max(np.abs(q-last))<.007
        last=q
        if 32<=t<m.RETURN_START:np.testing.assert_allclose(q,load_hold.load_plan()['reference'])
        if t>=m.RESTORE_END:assert f==a==0
    np.testing.assert_equal(m.recipe(m.DURATION_S)[0],np.zeros(7))
    assert m.plan()['stop']['temperature_c']==70
    assert m.plan()['stop']['encoder_speed_deg_s']==[10.]*6
    assert m.plan()['human_push_allowed'] is False


def test_temperature_policy_matches_follower_without_extra_experiment_limits():
    from evo_rlt.adapters.lerobot.rebot.feedback import TEMPERATURE_LIMIT_C,check_temperatures,MotorFeedbackError
    assert m.plan()['stop']['temperature_c']==TEMPERATURE_LIMIT_C
    assert not any('cool' in name for name in m.plan())
    assert not hasattr(m,'cool_start')
    check_temperatures({'shoulder_lift':45.,'elbow_flex':64.9})
    with pytest.raises(MotorFeedbackError):check_temperatures({'elbow_flex':70.})


def test_baseline_missing_contaminated_wrong_sign_or_unstable_rejects():
    ref=np.array(load_hold.load_plan()['reference'])
    with pytest.raises(CommandRejected,match='baseline'):m.State().frame(40.,ref,np.ones(6))
    for kind in ('ff','sign','drift'):
        r=baseline()
        if kind=='ff':r[-1]['feedforward_nm'][1]=.01
        elif kind=='sign':
            for x in r:x['native_gravity_prediction_nm'][2]=-6.5
        else:r[-1]['physical_deg'][2]+=1
        with pytest.raises(CommandRejected):m.State().observe(r,38.,r[-1]['physical_deg'])


def test_same_run_caps_and_residual_gate_prevent_unqualified_softening():
    rows=baseline();s=m.State();s.observe(rows,38.,rows[-1]['physical_deg'])
    pd=np.array(s.baseline['mean_pd_nm'])
    assert np.all(s.caps<=.95*pd+1e-12) and np.all(s.caps<=m.CAPS)
    assert np.all(s.caps[[0,4,5]]==0)
    ref=np.array(load_hold.load_plan()['reference'])
    with pytest.raises(CommandRejected,match='qualification'):s.frame(m.LOW_START-1.,ref,np.ones(6))
    bad=deepcopy(rows)
    for t in np.arange(m.FADE_START-2.,m.FADE_START,.05):
        bad.append(dict(elapsed_s=float(t),physical_deg=ref.tolist(),estimated_pd_hold_nm=[0.,.2,.8,.2,0.,0.]))
    with pytest.raises(CommandRejected,match='Remaining'):s.observe(bad,m.FADE_START,ref)
    assert not s.qualified
    s,_,q=qualified();assert s.qualified
    target,ff,_,_,_,kp,kd=s.frame(m.LOW_START+3.,q,np.array([0.,1.5,6.5,2.,0.,0.]))
    np.testing.assert_equal(kp,m.LOW_KP);np.testing.assert_equal(kd,m.LOW_KD)
    assert np.all(ff<=s.caps)
    q=target.copy();q[2]-=40
    with pytest.raises(CommandRejected,match='margin'):s.frame(m.LOW_START+4.,q,np.ones(6))


def test_assessment_requires_actual_low_gains_stationarity_and_five_degree_arrival():
    ref=np.array(load_hold.load_plan()['reference'])
    rows=[dict(elapsed_s=float(t),physical_deg=(ref-.1).tolist(),feedforward_nm=[0.]*6,position_kp=m.LOW_KP.tolist()) for t in np.arange(m.LOW_END-4.,m.LOW_END,.05)]
    good=m.effect_result(rows)['soft_static'];assert good['passed']
    assert not good['hand_drag_or_release_hover_accepted'] and not good['gravity_model_commissioned']
    for r in rows:r['position_kp']=list(KP)
    assert not m.effect_result(rows)['soft_static']['passed']
    for r in rows:r['position_kp']=m.LOW_KP.tolist();r['physical_deg'][2]-=5
    assert not m.effect_result(rows)['soft_static']['passed']
    rows[-1]['physical_deg'][0]+=1
    assert not m.effect_result(rows)['soft_static']['passed']


def test_actual_native_sender_keeps_real_native_config_and_rejects_changed_packet():
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from evo_rlt.adapters.lerobot.rebot.native_manual import NativeManualSender
    r=body();r._position_probe=None;r.motor_names=list(JOINTS)
    native=SeeedB601RSFollowerConfig(port='can1',cameras={})
    for name,value in vars(native).items():
        if not hasattr(r.config,name):setattr(r.config,name,value)
    r.config.max_relative_target=None;r.config.pos_vel_velocity=30.;r.config.temp_alarm_threshold_c=60.;r.config.temp_overheat_threshold_c=65.
    r.motor_type='rs';r.is_connected=True;r._in_safe_zero=False;r.bus=NS(poll_feedback_once=lambda:None)
    r._check_motor_temperatures=lambda *a,**k:None
    sent=[];r.motors={j:ReleaseGuard(NS(send_mit=lambda *a,j=j:sent.append((j,a)),get_state=lambda:NS(pos=0.,vel=0.),request_feedback=lambda:None),r.sft_home,j) for j in JOINTS}
    s=CompensationProbeScope(r,'leader',stage='soft-hold');r._compensation_probe=s
    s.soft_state,_,measured=qualified();original=deepcopy(vars(r.config))
    q,ff,*_=s.prepare_frame(m.LOW_START+3.,measured);kp,kd=s.pending[2:4]
    sender=NativeManualSender(r)
    sender.prepare(q,kp=kp,kd=kd,gravity=ff,gripper_kp=12.,gripper_kd=.05,gripper_feedforward_limit=3.5)
    sender.send();assert len(sent)==7 and vars(r.config)==original and s.pending is None
    for i,(j,args) in enumerate(sent[:6]):
        assert args==(math.radians(q[i]),0.,15.,m.LOW_KD[i],ff[i])
    s.prepare_frame(m.LOW_START+3.,measured)
    with pytest.raises(CommandRejected):sender.prepare(q,kp=np.array(kp)+.1,kd=kd,gravity=ff,gripper_kp=12.,gripper_kd=.05,gripper_feedforward_limit=3.5)
    with s.command({j+'.pos':float(v)/r.config.joint_directions[j] for j,v in zip(JOINTS,q)}):
        with pytest.raises(CommandRejected):s.motor_command(JOINTS[1],'send_mit',(math.radians(q[1]),0.,16.,5.,ff[1]),{})
    assert vars(r.config)==original


def test_cli_plan_only_never_authorizes_hand_drag(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation','--stage','soft-hold'])==0
    p=json.loads(capsys.readouterr().out);assert not p['execute'] and not p['human_push_allowed']
    with pytest.raises(SystemExit):main(['probe-compensation','--stage','soft-hold','--execute'])


def test_support_ramp_is_slow_enough_for_native_static_deflection():
    ts=np.linspace(38.,m.FADE_START,19001)
    fs=np.array([m.recipe(float(t))[2] for t in ts])
    rate=np.max(np.diff(fs)/np.diff(ts))
    # 8.5 Nm is the existing largest model hypothesis and native elbow Kp=150.
    # Static estimated correction stays below 0.7 deg/s, leaving transient margin.
    assert math.degrees(rate*8.5/150.)<.7


def test_five_degree_mean_admission_retains_the_independent_point_six_nm_peak_gate():
    assert math.degrees(m.RESIDUAL_MEAN_NM/15.)==pytest.approx(5.)
    ref=np.array(load_hold.load_plan()['reference'])
    for torque,allowed in ((.59,True),(.61,False)):
        s=m.State();rows=baseline();s.observe(rows,38.,rows[-1]['physical_deg'])
        q=ref.copy();q[3]-=math.degrees(torque/KP[3])
        for t in np.arange(m.FADE_START-2.,m.FADE_START,.05):
            rows.append(dict(elapsed_s=float(t),physical_deg=q.tolist(),estimated_pd_hold_nm=[0.,.1,.1,torque,0.,0.]))
        if allowed:
            s.observe(rows,m.FADE_START,q);assert s.qualified
        else:
            with pytest.raises(CommandRejected,match='Remaining'):s.observe(rows,m.FADE_START,q)


def test_low_gain_fixed_bias_is_not_compared_to_native_gain_baseline():
    s,rows,q=qualified();ref=np.array(load_hold.load_plan()['reference'])
    q=ref.copy();q[4]-=.35
    s.observe(rows,m.LOW_START+1.,q);s.observe(rows,m.LOW_START+1.4,q)
    q[4]=ref[4]-5.01
    with pytest.raises(CommandRejected,match='5.0-degree'):s.observe(rows,m.LOW_START+1.5,q)
    s=m.State();rows=baseline();s.observe(rows,38.,rows[-1]['physical_deg'])
    q=ref.copy();q[2]-=3.1
    s.observe(rows,40.,q)
    with pytest.raises(CommandRejected,match='worsened'):s.observe(rows,40.4,q)
