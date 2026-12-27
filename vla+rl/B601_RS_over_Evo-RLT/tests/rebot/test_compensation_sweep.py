"""Full-dose admission and paired PD validation without actuator access."""
import json
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.compensation_sweep import (
    ANCHOR,CAPS,DURATION_S,recipe,paired,effect_result,validate_baseline,validate_target,
)
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from tests.rebot.test_compensation_probe import candidate


def test_full_recipe_remains_low_and_reaches_combined_output_after_separate_sweeps():
    q=[];full=set();combined_at=None
    for t in np.linspace(0,DURATION_S,13001):
        target,axis,fraction,phase=recipe(float(t));validate_target(target);q.append(target)
        assert 0<=fraction<=1
        if fraction==1 and isinstance(axis,int):full.add(axis)
        if axis=='all' and combined_at is None:
            combined_at=t;assert full=={1,2,3}
    q=np.asarray(q)
    assert combined_at>=102 and np.max(np.abs(np.diff(q,axis=0))/.01)<.4
    assert np.array_equal(q[-1],np.zeros(7))
    with pytest.raises(CommandRejected):recipe(DURATION_S+.1)
    with pytest.raises(CommandRejected):validate_target(np.array([0.,1.01,0.,0.,0.,0.,0.]))


def test_full_dose_requires_unchanged_positive_stiffness_and_checked_model_output():
    r,s=candidate();s.stage='sweep'
    target,ff,*_=s.prepare_frame(33.,[0.]*7)
    assert ff[1]==pytest.approx(1.5) and np.all(np.abs(ff)<=CAPS)
    s.validate_prepared(target,KP,KD,ff,0.)
    with pytest.raises(CommandRejected):s.validate_prepared(target,[0.]*6,KD,ff,0.)
    s.pending=None
    target,ff,*_=s.prepare_frame(112.,[0.]*7)
    assert np.array_equal(ff,np.array([0.,1.5,6.7,2.,0.,0.]))


def evidence(root):
    path=root/'runs/rebot_acceptance/low';(path/'owners').mkdir(parents=True)
    outcome=dict(completed=True,home_before_disable=True,owner_closed_ok=True,samples=900)
    summary=dict(test='native gravity 5/10-percent A/B at unchanged position gains',
        error=None,owner_errors={},final_all_disabled=True,passed=False,
        plan=dict(position_kp=list(KP),position_kd=list(KD)),
        roles={r:outcome.copy() for r in ('follower','leader')},
        effects={n:dict(error_reduction_deg=.02,plateau_peak_to_peak_deg=.022) for n in ('shoulder_lift','elbow_flex')})
    (path/'summary.json').write_text(json.dumps(summary))
    arms={}
    for role in ('follower','leader'):
        uid={str(i):f'{role}{i}' for i in range(1,8)}
        arms[role]=dict(calibration_sha256=role,motor_identities=uid)
        rows=[dict(event='arm_identity_verified',calibration_sha256=role)]
        rows += [dict(event='identity_query_result',motor_id=i,status='received',expected_uid=uid[str(i)],
                      replies=[uid[str(i)]]) for i in range(1,8) for _ in range(2)]
        if role=='leader':rows.append(dict(event='compensation_probe_complete',wire_gains_verified=list(range(1,8)),
            wire_peak_feedforward_nm={'2':.153,'3':.675}))
        (path/'owners'/(role+'.jsonl')).write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    return path,arms


def test_stable_low_dose_data_does_not_relabel_the_failed_performance_grade(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import registered_arm
    path,arms=evidence(tmp_path)
    monkeypatch.setattr(registered_arm,'registration',lambda role,**k:arms[role])
    result=validate_baseline(path,root=tmp_path)
    assert result['safety_and_nonnegative_response_verified'] and result['low_dose_performance_passed'] is False
    assert len(result['owner_log_sha256'])==2
    data=json.loads((path/'summary.json').read_text());data['effects']['shoulder_lift']['error_reduction_deg']=-.01
    (path/'summary.json').write_text(json.dumps(data))
    with pytest.raises(CommandRejected,match='worsened'):validate_baseline(path,root=tmp_path)


def test_missing_wrong_or_unobserved_baseline_rejects_full_sweep(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import registered_arm
    with pytest.raises(CommandRejected,match='requires'):validate_baseline(None,root=tmp_path)
    with pytest.raises(CommandRejected,match='project-owned'):validate_baseline(tmp_path.parent,root=tmp_path)
    path,arms=evidence(tmp_path)
    monkeypatch.setattr(registered_arm,'registration',lambda role,**k:arms[role])
    f=path/'owners/leader.jsonl';rows=[json.loads(l) for l in f.read_text().splitlines()]
    rows[-1]['wire_peak_feedforward_nm']['3']=0.
    f.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    with pytest.raises(CommandRejected,match='not observed'):validate_baseline(path,root=tmp_path)


def measured_cycle(axis,phase,offset,gravity,*,motion=True):
    rows=[]
    for t in np.linspace(0,6,121):
        dq=.15*(1-np.cos(2*np.pi*t/6)) if motion else 0.
        velocity=.15*2*np.pi/6*np.sin(2*np.pi*t/6) if motion else 0.
        q=ANCHOR.copy();q[axis]+=dq
        v=np.zeros(7);v[axis]=velocity
        p=np.zeros(6);p[axis]=offset+KD[axis]*np.deg2rad(velocity)
        g=np.zeros(6);g[axis]=gravity
        rows.append(dict(elapsed_s=float(t),phase=phase,physical_deg=q.tolist(),
            diagnostic_encoder_velocity_deg_s=v.tolist(),estimated_pd_hold_nm=p.tolist(),
            native_gravity_prediction_nm=g.tolist()))
    return rows


def test_paired_estimate_removes_damping_and_requires_actual_bidirectional_motion():
    result=paired(measured_cycle(2,'j3_baseline',2.,2.),2)
    assert result['valid'] and result['paired_pd_hold_nm']==pytest.approx(2.)
    assert not paired(measured_cycle(2,'j3_baseline',2.,2.,motion=False),2)['valid']


def test_wrong_model_or_missing_full_response_cannot_pass_acceptance():
    rows=[]
    for axis,g in ((1,1.5),(2,6.7),(3,2.)):
        rows+=measured_cycle(axis,f'j{axis+1}_baseline',g,g)
        rows+=measured_cycle(axis,f'j{axis+1}_100',.1,g)
    held=[dict(phase='all_hold',elapsed_s=float(t),physical_deg=ANCHOR.tolist()) for t in np.linspace(110,116,100)]
    assert all(r['passed'] for r in effect_result(rows+held).values())
    for r in rows:
        if r['phase']=='j3_baseline':r['native_gravity_prediction_nm'][2]=20.
    assert not effect_result(rows+held)['elbow_flex']['passed']
    assert not effect_result(rows)['combined_full_hold']['passed']


def test_bad_model_is_rejected_before_nonzero_feedforward():
    from evo_rlt.adapters.lerobot.rebot.compensation_sweep import progress_check
    good=measured_cycle(1,'j2_baseline',1.5,1.5)
    checked=set();progress_check(good,12.,checked)
    assert (1,'baseline') in checked
    with pytest.raises(CommandRejected,match='disagrees'):
        progress_check(measured_cycle(1,'j2_baseline',.5,1.5),12.,set())
    with pytest.raises(CommandRejected,match='bidirectional'):
        progress_check(measured_cycle(1,'j2_baseline',1.5,1.5,motion=False),12.,set())


def test_full_cli_requires_baseline_and_support_before_hardware(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation','--stage','sweep'])==0
    assert '"baseline_required": true' in capsys.readouterr().out
    with pytest.raises(SystemExit):main(['probe-compensation','--stage','sweep','--execute','--supported'])


def test_diagnostic_recipe_keeps_all_feedforward_zero_and_same_motion_envelope():
    from evo_rlt.adapters.lerobot.rebot.compensation_sweep import baseline_recipe,BASELINE_DURATION_S
    r,s=candidate();s.stage='baseline';phases=set()
    assert s.duration==BASELINE_DURATION_S and np.array_equal(s.ff_caps,np.zeros(6))
    last=None
    for t in np.linspace(0,BASELINE_DURATION_S,641):
        q,axis,fraction,phase=baseline_recipe(float(t));validate_target(q);phases.add(phase)
        assert axis is None and fraction==0.
        if last is not None:assert np.max(np.abs(q-last))/.05<.4
        last=q
        target,ff,*_=s.prepare_frame(float(t),[0.]*7)
        assert np.array_equal(ff,np.zeros(6));s.validate_prepared(target,KP,KD,ff,0.)
        with pytest.raises(CommandRejected):s.validate_prepared(target,KP,KD,[0.,.01,0.,0.,0.,0.],0.)
        s.pending=None
    assert {'j2_baseline','j3_baseline','j4_baseline'}<=phases
    assert np.array_equal(last,np.zeros(7))
    with pytest.raises(CommandRejected):baseline_recipe(BASELINE_DURATION_S+.01)


def test_complete_baseline_distinguishes_collection_from_model_compatibility():
    from evo_rlt.adapters.lerobot.rebot.compensation_sweep import baseline_result
    rows=[]
    for axis,g,observed in ((1,1.5,.74),(2,6.7,6.7),(3,2.,2.)):
        rows+=measured_cycle(axis,f'j{axis+1}_baseline',observed,g)
    result=baseline_result(rows)
    assert all(r['measurement']['valid'] for r in result.values())
    assert not result['shoulder_lift']['passed'] and result['elbow_flex']['passed']
    assert result['shoulder_lift']['baseline_model_error_nm']==pytest.approx(.76)
    assert not baseline_result([])['wrist_flex']['passed']


def test_baseline_cli_plan_never_implies_compensation_acceptance(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation','--stage','baseline'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['compensation_applied'] is False and result['gravity_reference_verified'] is False
    assert result['feedforward_caps_nm']==[0.]*6
    with pytest.raises(SystemExit):main(['probe-compensation','--stage','baseline','--execute'])
