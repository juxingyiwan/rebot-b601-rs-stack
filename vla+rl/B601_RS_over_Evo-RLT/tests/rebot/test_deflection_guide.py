"""Closed-loop scalar dynamics and limits for the candidate, no hardware access."""
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.deflection_guide import (DeflectionGuide,
    LIGHT_DAMPING_BEGIN_DEG_S,LIGHT_DAMPING_FULL_DEG_S)
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected

KP=np.array([50.,150.,150.,50.,50.,50.])
BAND=np.array([.5,2.,2.,1.,.5,.5])
Q=np.array([0.,35.,35.,-4.,0.,0.,0.])
BOUNDS=np.array([[-145,145],[-1,170],[-1,200],[-80,90],[-90,90],[-130,130],[-1,270]])

def guide():return DeflectionGuide(Q,kp=KP,yield_nm=BAND,bounds=BOUNDS)

@pytest.mark.parametrize('axis',[0,1,2,3,4,5])
@pytest.mark.parametrize('direction',[-1,1])
def test_target_yields_both_ways_but_retains_spring_and_never_jumps(axis,direction):
    c=guide();c.update(0.,Q,allow_follow=True)
    q=Q.copy();q[axis]+=direction*5
    target=c.update(.02,q,allow_follow=True)
    assert abs(target[axis]-Q[axis])==pytest.approx(.24)
    for i in range(2,100):target=c.update(i*.02,q,allow_follow=True)
    assert KP[axis]*np.deg2rad(abs(q[axis]-target[axis]))==pytest.approx(BAND[axis])
    assert target[axis]!=q[axis]

def test_high_velocity_alone_never_moves_target_and_disarming_freezes_it():
    c=guide();c.update(0.,Q,np.ones(7)*19,allow_follow=True)
    assert np.array_equal(c.update(.02,Q,np.ones(7)*19,allow_follow=True),Q)
    q=Q.copy();q[1]+=4
    moved=c.update(.04,q,allow_follow=True)
    assert np.array_equal(c.update(.06,q,np.ones(7)*19,allow_follow=False),moved)
    assert c.state=='LOCKED'

@pytest.mark.parametrize('bias',[-.75,.75])
def test_measured_size_gravity_error_does_not_integrate_into_continuous_fall(bias):
    c=guide();q=Q.copy();v=0.;target=Q.copy();dt=.001
    positions=[];targets=[]
    for i in range(12000):
        if i%20==0:target=c.update(i*dt,q,allow_follow=True)
        # A loaded shoulder with uncompensated gravity; no human force.
        a=(KP[1]*np.deg2rad(target[1]-q[1])-10*v+bias)/.25
        v+=a*dt;q[1]+=np.rad2deg(v*dt)
        positions.append(q[1]);targets.append(target[1])
    assert np.ptp(targets)<1e-12
    assert np.ptp(positions[-1000:])<.001
    assert abs(q[1]-Q[1])<.3

def test_continuous_push_reverse_and_release_settles_with_residual_gravity():
    c=guide();q=Q.copy();v=0.;target=Q.copy();dt=.001;seen={};history=[]
    for i in range(16000):
        t=i*dt
        force=3.5 if 2<t<5 else -3.5 if 7<t<10 else 0.
        if i%20==0:target=c.update(t,q,allow_follow=True)
        a=(KP[1]*np.deg2rad(target[1]-q[1])-10*v+.75+force)/.25
        v+=a*dt;q[1]+=np.rad2deg(v*dt)
        if i in (1999,4999,6999,9999):seen[i]=q[1]
        history.append(q[1])
    assert seen[4999]>seen[1999]+5
    assert seen[9999]<seen[6999]-5
    assert np.ptp(history[-1000:])<.001
    assert abs(q[1]-seen[9999])<1.5

def test_bias_outside_band_is_explicitly_not_a_release_detector():
    # Documents the limitation: this must not be represented as a certified
    # arbitrary-pose hand-release sensor or a substitute for calibration.
    c=guide();q=Q.copy();c.update(0.,q,allow_follow=True)
    q[1]+=np.rad2deg(2.5/KP[1])
    assert c.update(.02,q,allow_follow=True)[1]>Q[1]

@pytest.mark.parametrize('time',[0.,-.1,.151,float('nan')])
def test_invalid_timing_rejected(time):
    c=guide();c.update(0.,Q,allow_follow=True)
    with pytest.raises(CommandRejected):c.update(time,Q,allow_follow=True)

def test_target_does_not_follow_gripper_and_physical_feedback_is_checked():
    c=guide();c.update(0.,Q,allow_follow=True);q=Q.copy();q[6]=100
    assert c.update(.02,q,allow_follow=True)[6]==Q[6]
    q[1]=171
    with pytest.raises(CommandRejected):c.update(.04,q,allow_follow=True)


def test_local_force_budget_preserves_legacy_spread_gate():
    from tests.rebot.test_official_basic import calibration_rows
    from evo_rlt.adapters.lerobot.rebot.manual_control import identify_gravity
    rows,_=calibration_rows()
    for r in rows:
        if r['axis']==3:
            ripple=.22*np.sin(2*np.pi*r['q'][3]/2.5)
            r['torques'][3]+=ripple
            r['target'][3]+=np.rad2deg(ripple/KP[3])
    with pytest.raises(CommandRejected,match='inconsistent local'):identify_gravity(rows)
    _,evidence=identify_gravity(rows,deflection_yield_nm=BAND)
    assert evidence['4']['scale_range']>.15
    assert evidence['4']['force_budget_nm']<evidence['4']['force_budget_limit_nm']


def test_tight_scale_spread_does_not_override_insufficient_force_margin():
    from tests.rebot.test_official_basic import calibration_rows
    from evo_rlt.adapters.lerobot.rebot.manual_control import identify_gravity
    rows,_=calibration_rows()
    for r in rows:
        if r['axis']==3:
            torque=r['direction']*.7
            r['torques'][3]+=torque;r['target'][3]+=np.rad2deg(torque/KP[3])
    identify_gravity(rows)  # Legacy ratio gate passes this high-friction case.
    with pytest.raises(CommandRejected,match='yielding margin'):
        identify_gravity(rows,deflection_yield_nm=BAND)


def test_local_shoulder_ratio_is_diagnostic_and_budget_checks_applied_model():
    from tests.rebot.test_official_basic import calibration_rows
    from evo_rlt.adapters.lerobot.rebot.manual_control import identify_gravity
    rows,local=calibration_rows()
    legacy,_=identify_gravity(rows)
    applied,evidence=identify_gravity(rows,deflection_yield_nm=BAND)
    assert legacy[1]==pytest.approx(local[1])
    assert applied[1]==1. and np.allclose(applied[2:],local[2:])
    shoulder=evidence['2']
    assert shoulder['fitted_local_scale']==pytest.approx(local[1])
    assert shoulder['scale_policy']=='native_shoulder_model'
    assert shoulder['force_budget_terms_nm']['model_residual']==pytest.approx(1.8*(1.-local[1]))
    # A perfectly consistent local ratio must not hide excessive error in the
    # actually commanded unscaled model, or trigger a fallback to that ratio.
    for r in rows:
        if r['axis']==1:
            r['model'][1]=8.
            delta=8.*.82-1.8*.82
            r['torques'][1]+=delta
            r['target'][1]+=np.rad2deg(delta/KP[1])
    identify_gravity(rows)
    with pytest.raises(CommandRejected,match='yielding margin'):
        identify_gravity(rows,deflection_yield_nm=BAND)


@pytest.mark.parametrize('axis,bias_limit',[(1,1.),(2,1.31)])
@pytest.mark.parametrize('inertia',[.05,.25,.75])
@pytest.mark.parametrize('direction',[-1,1])
def test_lighter_candidate_release_and_speed_with_quantized_encoder(axis,bias_limit,inertia,direction):
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    from evo_rlt.adapters.lerobot.rebot.manual_control import EncoderVelocity,HandGuideDamping
    # Illustrative scalar stress cases, not identified whole-arm inertia bounds.
    q=Q.copy();q[axis]=60.;c=DeflectionGuide(q,kp=KP,yield_nm=LIGHT_YIELD_NM,bounds=BOUNDS)
    encoder=EncoderVelocity();damping=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    target=q.copy();v=0.;kd=LIGHT_KD.copy();positions=[];targets=[]
    for n in range(12000):
        t=n*.001;human=3.5 if 1<t<3 else -3.5 if 6<t<8 else 0.
        if n%30==0:
            measured=np.round(q/.022)*.022
            raw,filtered=encoder.update(t,measured)
            assert np.max(np.abs(raw[:6]))<30. and np.max(np.abs(filtered[:6]))<20.
            target=c.update(t,measured,filtered,allow_follow=True);kd=damping.update(t,filtered)
            assert np.all(kd>=LIGHT_KD) and np.all(kd<=np.array([3.,10.,10.,5.,4.,4.]))
        a=(KP[axis]*np.deg2rad(target[axis]-q[axis])-kd[axis]*v+direction*bias_limit+human)/inertia
        v+=a*.001;q[axis]+=np.rad2deg(v*.001)
        positions.append(q[axis]);targets.append(target[axis])
    assert np.ptp(positions[-1000:])<.001 and np.ptp(targets[-1000:])<.001
    assert np.max(np.abs(np.array(positions[8000:])-positions[8000]))<2.


@pytest.mark.parametrize('inertia',[.003,.01,.03,.1])
@pytest.mark.parametrize('bias',[-.6,-.4875,-.46875,.46875,.4875,.6])
def test_lighter_wrist_reversal_and_release_with_quantized_feedback(inertia,bias):
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    from evo_rlt.adapters.lerobot.rebot.manual_control import EncoderVelocity,HandGuideDamping
    # Illustrative wrist scalar cases at the full 75% calibration error budget;
    # these are not identified physical inertia or full-workspace guarantees.
    axis=3;dt=.0002;q=Q.copy()
    c=DeflectionGuide(q,kp=KP,yield_nm=LIGHT_YIELD_NM,bounds=BOUNDS)
    encoder=EncoderVelocity();damping=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    target=q.copy();v=0.;kd=LIGHT_KD.copy();positions=[];targets=[];seen={}
    for n in range(60000):
        t=n*dt;human=1.8 if 1<t<3 else -1.8 if 6<t<8 else 0.
        if n%150==0:
            measured=np.round(q/.022)*.022
            raw,filtered=encoder.update(t,measured)
            assert abs(raw[axis])<30. and abs(filtered[axis])<20.
            target=c.update(t,measured,filtered,allow_follow=True);kd=damping.update(t,filtered)
            assert 2.8-1e-9<=kd[axis]<=5.+1e-9
        a=(KP[axis]*np.deg2rad(target[axis]-q[axis])-kd[axis]*v+bias+human)/inertia
        v+=a*dt;q[axis]+=np.rad2deg(v*dt)
        if n in (4999,14999,29999,39999):seen[n]=q[axis]
        positions.append(q[axis]);targets.append(target[axis])
    assert seen[14999]>seen[4999]+2. and seen[39999]<seen[29999]-2.
    assert np.ptp(positions[-5000:])<.001 and np.ptp(targets[-5000:])<.001
    assert max(abs(np.array(positions[40000:])-positions[40000]))<2.


def test_wrist_reduced_breakaway_keeps_other_axes_and_high_speed_damping():
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping
    previous_band=np.array([.5,1.5,1.8,1.,.5,.5])
    previous_kd=np.array([3.,6.,6.,5.,4.,4.])
    old=DeflectionGuide(Q,kp=KP,yield_nm=previous_band,bounds=BOUNDS)
    new=DeflectionGuide(Q,kp=KP,yield_nm=LIGHT_YIELD_NM,bounds=BOUNDS)
    q=Q.copy();q[3]+=np.rad2deg(.9/KP[3])
    for g in (old,new):g.update(0.,Q,allow_follow=True)
    old_target=old.update(.03,q,allow_follow=True)
    new_target=new.update(.03,q,allow_follow=True)
    assert old_target[3]==Q[3] and Q[3]<new_target[3]<q[3]
    assert np.array_equal(LIGHT_YIELD_NM[[0,1,2,4,5]],previous_band[[0,1,2,4,5]])
    assert np.array_equal(LIGHT_KD[[0,1,2,4,5]],previous_kd[[0,1,2,4,5]])
    d=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    d.update(0.,np.zeros(7));v=np.zeros(7);v[3]=18.
    for n in range(1,6):kd=d.update(n*.03,v)
    assert kd[3]==pytest.approx(5.)


def test_wrist_schedule_reduces_moving_resistance_without_changing_other_axes():
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_KD
    from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping
    old=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=4.,full_deg_s=12.)
    new=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,
                        full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    negative=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,
                             full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    t=0.
    for speed in (0.,4.,8.,10.,12.,16.,18.,12.,0.):
        for _ in range(25):
            v=np.full(7,speed)
            before=old.update(t,v);after=new.update(t,v);reverse=negative.update(t,-v)
            assert np.allclose(after[[0,1,2,4,5]],before[[0,1,2,4,5]])
            assert np.allclose(after,reverse)
            assert np.all(-after*np.deg2rad(v[:6])**2<=0.)
            assert np.all(after>=LIGHT_KD) and np.all(after<=np.array([3.,10.,10.,5.,4.,4.]))
            t+=.02
        if 8.<=speed<=12.:assert after[3]<=before[3]-.8
        if speed>=18.:assert after[3]==pytest.approx(5.)
    assert after[3]==pytest.approx(2.8)


@pytest.mark.parametrize('begin,full',[
    ([4.]*5,[12.]*6),([4.]*6,[12.]*7),([[4.]*6],[12.]*6),
    ([4.]*6,[[12.]*6]),([4.]*3+[float('nan')]+[4.]*2,12.),
    (4.,[12.]*3+[float('inf')]+[12.]*2),
    ([4.]*3+[-1.]+[4.]*2,12.),([4.]*3+[12.]+[4.]*2,12.),
    (4.,[12.]*3+[3.]+[12.]*2),(4.,[12.]*3+[18.1]+[12.]*2),
    ('invalid',12.),(4.,None),
])
def test_damping_rejects_malformed_or_unsafe_axis_schedules(begin,full):
    from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping
    with pytest.raises(CommandRejected):HandGuideDamping(begin_deg_s=begin,full_deg_s=full)


def test_scalar_damping_defaults_remain_equivalent_and_arrays_are_copied():
    from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping
    begin=np.full(6,8.);full=np.full(6,18.)
    scalar=HandGuideDamping();vector=HandGuideDamping(begin_deg_s=begin,full_deg_s=full)
    begin[:]=0.;full[:]=1.
    for t in np.arange(0.,2.,.02):
        v=np.full(7,18.*np.sin(t*4.))
        assert np.array_equal(scalar.update(t,v),vector.update(t,v))


@pytest.mark.parametrize('direction',[-1.,1.])
def test_wrist_v2_yields_to_smaller_push_and_retains_release_margin(direction):
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    previous=LIGHT_YIELD_NM.copy();previous[3]=.8
    old=DeflectionGuide(Q,kp=KP,yield_nm=previous,bounds=BOUNDS)
    new=DeflectionGuide(Q,kp=KP,yield_nm=LIGHT_YIELD_NM,bounds=BOUNDS)
    for c in (old,new):c.update(0.,Q,allow_follow=True)
    q=Q.copy();q[3]+=direction*np.rad2deg(.725/KP[3])
    assert old.update(.03,q,allow_follow=True)[3]==Q[3]
    moved=new.update(.03,q,allow_follow=True)
    assert 0<direction*(moved[3]-Q[3])<direction*(q[3]-Q[3])
    assert KP[3]*np.deg2rad(abs(q[3]-moved[3]))==pytest.approx(.625)
    # At a newly reached target, the entire admitted residual must not move it.
    frozen=new.target.copy();q=frozen.copy();q[3]+=direction*np.rad2deg(.46875/KP[3])
    for n in range(2,102):
        assert np.array_equal(new.update(n*.03,q,allow_follow=True),frozen)
    assert LIGHT_KD[3]==2.8


def test_v3_wrist_remains_light_at_common_hand_speed_and_brakes_before_guard():
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_KD
    from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping
    old=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=[4,4,4,8,4,4],full_deg_s=[12,12,12,16,12,12])
    new=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    t=0.
    for speed in (0.,10.,12.,13.,16.,18.,-12.,0.):
        for _ in range(25):
            v=np.full(7,speed);a=old.update(t,v);b=new.update(t,v);t+=.02
            np.testing.assert_array_equal(a[[0,1,2,4,5]],b[[0,1,2,4,5]])
        if abs(speed)<=12.:assert b[3]==pytest.approx(2.8)
        if speed==12.:assert b[3]<a[3]-.9
        if speed==18.:assert b[3]==pytest.approx(5.)
