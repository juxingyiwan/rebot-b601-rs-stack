"""Synthetic evidence only; these tests never establish a physical calibration."""
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.gravity_calibration import (
    SCHEMA, analyze, coordinate_fit, paired_measurements, fit_scale,
)
from evo_rlt.adapters.lerobot.rebot import leader, dual_control
from evo_rlt.adapters.lerobot.rebot.compensation_probe import pd_position_effort
from tests.rebot.test_leader import parameters, native_config, FakeNativeSender, history
from tests.rebot.test_control import plant


def coordinates():
    sign = np.array([1,-1,1,-1,1,1]); offset = np.array([0,20,0,-10,3,5])
    return [dict(motor_deg=[x]*6, model_deg=(sign*x+offset).tolist()) for x in (-3,0,3)]


def model(q):
    return np.array([0., 2.+.1*q[1], 0., 0., 0., 0.])


def sweep():
    t = np.linspace(0,40,801)
    q = np.zeros((len(t),7)); q[:,1] = 5.-5.*np.cos(np.pi*t/20.)
    v = np.gradient(q,t,axis=0)
    kp = np.array([50,150,150,50,50,50]); kd = np.array([3,10,10,5,4,4])
    rows = []
    for i in range(len(t)):
        # Known independent plant: 90% gravity + odd Coulomb friction.
        effort = .9*model(q[i])+.15*np.sign(v[i,:6])+kd*np.deg2rad(v[i,:6])
        target=q[i].copy(); target[:6]+=np.rad2deg(effort/kp)
        rows.append(dict(elapsed_s=float(t[i]), physical_deg=q[i].tolist(),
                         pd_target_physical_deg=target.tolist(), position_kp=kp.tolist(),
                         position_kd=kd.tolist(), feedback_age_s=[.01]*6,feedforward_nm=[0.]*6))
    return rows


def test_direction_and_offset_come_from_independent_physical_poses():
    frame, error = coordinate_fit(coordinates())
    assert frame.sign == (1.,-1.,1.,-1.,1.,1.)
    assert frame.offset_deg == (0.,20.,0.,-10.,3.,5.)
    assert error == [0.]*6


@pytest.mark.parametrize('fault',['frozen','proportional','nonfinite'])
def test_coordinate_data_cannot_hide_scale_or_missing_motion(fault):
    rows = coordinates()
    if fault=='frozen': rows[0]=deepcopy(rows[1]); rows[2]=deepcopy(rows[1])
    elif fault=='proportional':
        for row in rows: row['model_deg'][0] *= 2
    else: rows[0]['model_deg'][0]=float('nan')
    with pytest.raises(ValueError): coordinate_fit(rows)


def test_paired_motion_recovers_known_gravity_scale_without_friction_bias():
    result=fit_scale(paired_measurements(sweep(),1,model))
    assert result['scale']==pytest.approx(.9,abs=.001)
    assert result['bias_nm']==0 and result['held_out_max_error_nm']<.01


@pytest.mark.parametrize('fault',['stale','clock','ff','gain','micro','frozen','one_direction','target_missing','wrong_pose'])
def test_bad_pd_measurements_cannot_produce_a_fit(fault):
    rows=sweep()
    if fault=='stale': rows[3]['feedback_age_s'][2]=.2
    elif fault=='clock': rows[3]['elapsed_s']=rows[2]['elapsed_s']
    elif fault=='ff': rows[3]['feedforward_nm'][1]=.01
    elif fault=='gain': rows[3]['position_kp'][1]=0
    elif fault=='target_missing': del rows[3]['pd_target_physical_deg']
    elif fault=='one_direction': rows=rows[:400]
    elif fault=='wrong_pose':
        for row in rows[401:]: row['physical_deg'][2]=10.
    else:
        for row in rows: row['physical_deg'][1]*=(.01 if fault=='micro' else 0.)
    with pytest.raises((ValueError,KeyError)):
        fit_scale(paired_measurements(rows,1,model))


def test_fit_rejects_no_excitation_wrong_sign_and_inconsistent_validation():
    for x,y in [([2.]*6,[1.]*6),([1,2,3,4,5,6],[-1,-2,-3,-4,-5,-6]),
                ([1,2,3,4,5,6],[1,2,3,4,5,3])]:
        with pytest.raises(ValueError): fit_scale([dict(model_nm=a,paired_pd_nm=b) for a,b in zip(x,y)])


def test_analysis_is_candidate_only_and_requires_binding_and_contact_evidence():
    expected=dict(role='leader',urdf_sha256='synthetic',zero_reference_sha256='synthetic-zero')
    data=dict(schema=SCHEMA,**expected,contact_free_verified=True,away_from_stops_verified=True,
              payload_description='synthetic no payload', coordinate_method='synthetic independently measured poses',
              coordinate_samples=coordinates(),sweeps=[dict(axis=1,rows=sweep())])
    result=analyze(data,expected=expected,gravity_factory=lambda frame:model)
    assert result['candidate_fit_valid'] and not result['gravity_execution_ready']
    assert not result['commissioned'] and not result['motor_enable_or_motion_sent']
    for field,value in [('contact_free_verified',False),('zero_reference_sha256','changed'),('coordinate_method','')]:
        bad=deepcopy(data);bad[field]=value
        assert not analyze(bad,expected=expected,gravity_factory=lambda frame:model)['candidate_fit_valid']


def test_pd_estimate_uses_active_target_not_next_command():
    # At feedback time the old target is zero; next command may be 1deg.
    old=np.zeros(7); measured=np.full(7,-.1)
    expected=np.array([50,150,150,50,50,50])*np.deg2rad(.1)
    np.testing.assert_allclose(pd_position_effort(old,measured),expected)
    assert not np.allclose(pd_position_effort(np.ones(7),measured),expected)


def test_installed_urdf_recomputes_gravity_for_each_measured_pose():
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.gravity_reference import GravityFrame
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    config=plugin.SeeedB601RSFollowerConfig(port='can1',cameras={})
    model=dual_control.DriverGravity(NS(config=config,motor_names=JOINTS),
                                    frame=GravityFrame((1.,)*6,(0.,)*6))
    zero=np.zeros(7); bent=zero.copy();bent[1]=20.;bent[2]=15.
    first=model(zero); second=model(bent); third=model(zero)
    assert np.max(np.abs(second-first))>.1
    np.testing.assert_allclose(third,first,rtol=0,atol=1e-12)


def test_installed_native_sender_emits_official_candidate_gains():
    from tests.rebot.test_native_manual import native_plant,prepare
    robot,state,sender=native_plant(); original=deepcopy(vars(robot.config))
    prepare(sender,kp=[15.]*6,kd=[2.5]*6,gravity=[.1,.2,.3,.4,.5,.6])
    sender.send()
    for axis,(_,packet) in enumerate(state['calls'][:6]):
        assert packet==pytest.approx((0.,0.,15.,2.5,.1*(axis+1)))
    assert vars(robot.config)==original


def test_official_candidate_blends_gains_scales_fresh_gravity_and_preserves_home(monkeypatch):
    clock=[1.]; now=NS(monotonic=lambda:clock[0])
    monkeypatch.setattr(dual_control,'time',now);monkeypatch.setattr(leader,'time',now)
    robot,state=plant(); native_config(robot); original=deepcopy(vars(robot.config))
    trial=parameters(); trial.update(manual_kp=[15.]*6,damping=[2.5]*6+[1.5],
                                    gravity_scale=[1.,.98,.98,1.,1.,1.],transition_seconds=1.)
    seen=[]
    def gravity(q): seen.append(np.array(q)); return np.full(6,.5+q[1]*.01)
    rt=leader.LeaderRuntime(robot,'leader',trial=trial,gravity=gravity,sender_factory=FakeNativeSender)
    history(rt,clock);rt.prepare(epoch=1,physical=[0.]*7,mode='manual');clock[0]+=.001;rt.commit(epoch=1)
    for _ in range(60):clock[0]+=.02;rt.tick()
    assert rt.ready_announced
    assert [c[2] for _,c in state['calls'][-7:-1]]==[15.]*6
    assert [c[3] for _,c in state['calls'][-7:-1]]==[2.5]*6
    state['physical'][1]=.1; clock[0]+=.02;rt.tick()
    assert seen[-1][1]==pytest.approx(.1)
    assert state['calls'][-6][1][4]==pytest.approx(.501*.98)
    assert vars(robot.config)==original
    clock[0]+=.02;rt.prepare(epoch=2,physical=state['physical'],mode='position');clock[0]+=.001;rt.commit(epoch=2)
    assert not rt.ready_announced and rt.release_started is not None
    for _ in range(60):clock[0]+=.02;rt.tick()
    assert rt.transition_started is None and rt.release_started is None
    assert vars(robot.config)==original


@pytest.mark.parametrize('key,value',[('manual_kp',[float('nan')]*6),('manual_kp',[16.]*6),
    ('gravity_scale',[1.21]*6),('gravity_scale',[True]*6),('transition_seconds',0.),
    ('transition_seconds',True),('damping',[0.]*7)])
def test_bad_manual_parameters_fail_before_native_sender(key,value):
    data=parameters();data[key]=value
    with pytest.raises(ValueError):dual_control.ManualProfile.from_dict(data)


def test_full_sweep_rejects_unverified_coordinates_before_hardware(tmp_path,monkeypatch):
    pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot import compensation_probe,compensation_sweep,maintenance
    monkeypatch.setattr(compensation_sweep,'validate_baseline',lambda _: {})
    monkeypatch.setattr(maintenance,'preflight',lambda:pytest.fail('CAN before reference validation'))
    with pytest.raises(ValueError,match='unverified'):
        compensation_probe.execute_compensation(tmp_path/'never_created',stage='sweep',baseline='synthetic')
    assert not (tmp_path/'never_created').exists()
