from copy import deepcopy
import json
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import reference_dose as m,load_hold
from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope,plan_summary
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_position_probe import body


def fake_rows(incorrect=False):
    ref=np.array(load_hold.load_plan()['reference']);error=np.array([0.,.6,2.8,2.1,0.,0.,0.]);model=np.array([0.,1.5,6.5,2.,0.,0.]);effort=np.asarray(KP)*np.deg2rad(error[:6]);caps=np.minimum(m.CAPS,.5*effort);rows=[]
    for t in np.arange(m.BASELINE_START,m.RETURN_START,.05):
        _,axis,f,_=m.recipe(float(t));ff=np.zeros(6)
        for i in (m.ACTIVE if axis=='all' else () if axis is None else (axis,)):ff[i]=min(f*model[i],caps[i])
        q=ref-error;q[:6]+=np.rad2deg(ff/np.asarray(KP))*(-1 if incorrect else 1)
        pd=np.asarray(KP)*np.deg2rad(ref[:6]-q[:6])
        rows.append(dict(elapsed_s=float(t),physical_deg=q.tolist(),feedforward_nm=ff.tolist(),
            estimated_pd_hold_nm=pd.tolist(),native_gravity_prediction_nm=model.tolist(),native_reported_torque_nm=[0.]*7))
    return rows


def test_same_recorded_route_zero_return_and_bounded_doses():
    for t in np.linspace(0,m.DURATION_S,2821):
        q,axis,f,_=m.recipe(float(t));load_hold.validate_target(q)
        assert axis in (None,1,2,3,'all') and 0<=f<=.5
        if t>=m.RETURN_START-2.:assert f==0
    np.testing.assert_equal(m.recipe(m.DURATION_S)[0],np.zeros(7))
    assert m.plan()['same_run_pd_fraction_cap']==.5
    assert m.plan()['assessment']['pose_error_deg']==5.
    assert m.plan()['position_kp']==list(KP) and not m.plan()['gravity_reference_verified']


def test_no_baseline_or_wrong_sign_cannot_authorize_feedforward():
    s=m.DoseState()
    with pytest.raises(CommandRejected):s.feedforward(np.ones(6),1,.1)
    rows=fake_rows();bad=[deepcopy(r) for r in rows if r['elapsed_s']<m.BASELINE_END]
    for r in bad:r['native_gravity_prediction_nm'][2]*=-1
    with pytest.raises(CommandRejected,match='sign'):s.observe(bad,m.BASELINE_END,bad[-1]['physical_deg'])
    for r in bad:r['feedforward_nm'][1]=.01
    with pytest.raises(CommandRejected,match='ZERO'):m.DoseState().observe(bad,m.BASELINE_END,bad[-1]['physical_deg'])


def test_fresh_local_pd_caps_preserve_half_the_original_position_effort():
    rows=fake_rows();s=m.DoseState();baseline=[r for r in rows if r['elapsed_s']<m.BASELINE_END]
    s.observe(baseline,m.BASELINE_END,baseline[-1]['physical_deg']);ref=np.array(load_hold.load_plan()['reference'])
    ff=s.feedforward(np.full(6,100.),'all',.5)
    assert np.all(ff<=m.CAPS) and np.all(ff<=s.caps)
    assert np.all(ff[[0,4,5]]==0)
    pd=np.array(s.baseline['pd_position_effort_nm']);assert np.all(ff<=.5*pd+1e-12)
    s.observe(rows,m.RETURN_START+1.,np.zeros(7))  # planned return is not mistaken for a wrong-direction dose


def test_wrong_direction_or_absent_improvement_rejects_next_dose():
    rows=fake_rows(incorrect=True);s=m.DoseState()
    with pytest.raises(CommandRejected):s.observe(rows,m.COMBINED_END,rows[-1]['physical_deg'])
    rows=fake_rows();ref=np.array(load_hold.load_plan()['reference']);s=m.DoseState();baseline=[r for r in rows if r['elapsed_s']<m.BASELINE_END];s.observe(baseline,m.BASELINE_END,baseline[-1]['physical_deg'])
    q=ref.copy();q[2]-=4.
    s.observe(baseline,m.BASELINE_END+1.,q)
    with pytest.raises(CommandRejected,match='worsened'):s.observe(baseline,m.BASELINE_END+1.31,q)


def test_response_assessment_does_not_approve_gravity_or_manual_mode():
    result=m.effect_result(fake_rows());assert all(r['passed'] for r in result.values())
    combined=result['combined'];assert not combined['gravity_calibrated'] and not combined['manual_release_hover_accepted']
    assert max(combined['max_abs_error_deg'][:6])<2.
    assert not m.effect_result([])['reference_dose']['passed']


def test_scope_retains_native_gain_identity_and_requires_current_baseline():
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    r=body();r._position_probe=None;r.motor_names=list(JOINTS)
    r.config.gravity_urdf_path=SeeedB601RSFollowerConfig(port='can1',cameras={}).gravity_urdf_path
    original=deepcopy(vars(r.config));s=CompensationProbeScope(r,'leader',stage='reference-dose');r._compensation_probe=s
    q,ff,*_=s.prepare_frame(m.BASELINE_END-1.,[0.]*7);assert np.array_equal(ff,np.zeros(6));s.pending=None
    with pytest.raises(CommandRejected):s.prepare_frame(m.BASELINE_END+1.,[0.]*7)
    assert s.duration==m.DURATION_S and vars(r.config)==original


def test_cli_is_plan_only_without_execute_and_onsite_flags(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation','--stage','reference-dose'])==0
    assert json.loads(capsys.readouterr().out)['execute'] is False
    with pytest.raises(SystemExit):main(['probe-compensation','--stage','reference-dose','--execute'])


def test_temperature_uses_the_same_follower_guard_without_extra_cold_gate():
    from evo_rlt.adapters.lerobot.rebot.feedback import TEMPERATURE_LIMIT_C,MotorFeedbackError
    r={name:dict(samples=[{i:dict(temperature_c=45.) for i in range(1,8)}]) for name in ('leader','follower')}
    m.require_shared_temperature(r)
    r['leader']['samples'][-1][3]['temperature_c']=TEMPERATURE_LIMIT_C
    with pytest.raises(MotorFeedbackError):m.require_shared_temperature(r)
    assert m.plan()['stop']['temperature_c']==TEMPERATURE_LIMIT_C
    assert 'cool_start_temperature_c' not in m.plan()
    assert m.plan()['peak_target_speed_deg_s']<.7
