import json
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import load_hold as m
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope,plan_summary
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from tests.rebot.test_position_probe import body


def test_selected_complete_pose_is_compatible_with_shared_precision_margin():
    p=m.plan();data=m.load_plan()
    assert p['leader_reference_deg'][2]==pytest.approx(13.718263339467713)
    assert p['execute_allowed'] and not p['execution_blockers'] and not p['limit_violations']
    assert data['compatible_with_shared_limits']
    assert data['reference'][6]==pytest.approx(-0.06591952305164839)


def test_slow_two_segment_round_trip_math_is_preserved():
    p=m.plan();ref=np.array(m.load_plan()['reference'])
    assert p['peak_target_speed_deg_s']<.4
    last=None
    for t in np.linspace(0,m.DURATION_S,1581):
        q,axis,dose,_=m.recipe(float(t));m.validate_target(q)
        assert axis is None and dose==0
        if last is not None:assert np.max(np.abs(q-last))/.1<.4
        last=q
    np.testing.assert_equal(m.recipe(80.)[0],ref)
    np.testing.assert_equal(m.recipe(m.DURATION_S)[0],np.zeros(7))
    assert p['position_kp']==list(KP) and p['position_kd']==list(KD) and p['feedforward_caps_nm']==[0.]*6


@pytest.mark.parametrize('time',[-1.,159.,float('nan'),float('inf')])
def test_invalid_time_cannot_generate_a_motor_target(time):
    with pytest.raises(CommandRejected):m.recipe(time)


def test_new_reference_is_not_the_legacy_five_degree_probe():
    p=plan_summary(stage='load-hold');assert p['leader_reference_deg'][2]>13.
    assert p['stage']=='load-hold' and p['follower_target_deg']==[0.]*7
    q=np.zeros(7);q[1:3]=5.
    with pytest.raises(CommandRejected):m.validate_target(q)


def test_arbitrary_off_path_targets_are_rejected():
    q=m.recipe(80.)[0].copy();q[0]+=.01
    with pytest.raises(CommandRejected):m.validate_target(q)
    with pytest.raises(CommandRejected):m.inside(Path('/tmp'), '../outside')


def test_asset_tamper_is_rejected_before_runtime(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import registered_arm
    root=m.PROJECT_ROOT
    pose_cfg=root/'configs/hardware/rebot_test_pose.json'
    if not pose_cfg.is_file():
        pytest.skip('Lab-local rebot_test_pose.json not present in public overlay checkout')
    selected=json.loads(pose_cfg.read_text());rel=selected['selected_pose'];p=json.loads((root/rel).read_text())
    paths=['configs/hardware/rebot_test_pose.json',rel,p['binding']['zero_reference'],str(Path(rel).parent/p['capture'])]
    for name in paths:
        out=tmp_path/name;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((root/name).read_bytes())
    arm=registered_arm.registration('leader');monkeypatch.setattr(registered_arm,'registration',lambda *a,**k:arm)
    assert m.load_plan.__wrapped__(tmp_path,strict=False)['reference']==p['physical_deg']
    z=tmp_path/p['binding']['zero_reference'];z.write_text('{}')
    with pytest.raises(CommandRejected,match='binding changed'):m.load_plan.__wrapped__(tmp_path)


def observations(offset=0.,drift=0.):
    ref=np.array(m.load_plan()['reference']);rows=[]
    for i,t in enumerate(np.arange(80.,90.,.05)):
        q=ref.copy();q[2]+=offset+i*drift
        rows.append(dict(elapsed_s=float(t),physical_deg=q.tolist(),native_reported_torque_nm=[0.]*7))
    return rows


def test_stationary_and_arrived_are_independent_assessments():
    assert m.plan()['assessment']['pose_error_deg']==5.
    good=m.effect_result(observations())['load_hold'];assert good['passed']
    fixed_offset=m.effect_result(observations(offset=-2.8))['load_hold']
    assert fixed_offset['stationary'] and fixed_offset['at_demonstrated_pose'] and fixed_offset['passed']
    boundary=m.effect_result(observations(offset=-5.))['load_hold']
    assert boundary['at_demonstrated_pose'] and boundary['passed']
    too_far=m.effect_result(observations(offset=-5.01))['load_hold']
    assert too_far['stationary'] and not too_far['at_demonstrated_pose'] and not too_far['passed']
    drifting=m.effect_result(observations(drift=.005))['load_hold']
    assert drifting['at_demonstrated_pose'] and not drifting['stationary'] and not drifting['passed']
    assert not good['motor_state_proves_contact_free'] and not good['gravity_or_release_hover_accepted']


def test_stale_or_missing_hold_cannot_pass():
    assert not m.effect_result([])['load_hold']['passed']
    a=observations();a[15]['elapsed_s']=a[14]['elapsed_s']
    assert not m.effect_result(a)['load_hold']['passed']


def test_load_scope_keeps_original_native_gains_and_zero_feedforward():
    r=body();original=deepcopy(vars(r.config));s=CompensationProbeScope(r,'leader',stage='load-hold')
    r._compensation_probe=s;q,ff,*_=s.prepare_frame(80.,[0.]*7)
    assert s.duration==m.DURATION_S and np.array_equal(ff,np.zeros(6))
    s.validate_prepared(q,KP,KD,ff,0.)
    with pytest.raises(CommandRejected):s.validate_prepared(q,[15.]*6,KD,ff,0.)
    with pytest.raises(CommandRejected):s.validate_prepared(q,KP,KD,np.ones(6),0.)
    assert vars(r.config)==original


def test_load_hold_cli_defaults_to_plan_without_hardware(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation','--stage','load-hold'])==0
    output=json.loads(capsys.readouterr().out)
    assert output['execute'] is False and output['execute_allowed'] and not output['execution_blockers']
    with pytest.raises(SystemExit):main(['probe-compensation','--stage','load-hold','--execute'])
