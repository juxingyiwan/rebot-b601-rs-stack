import copy
import json

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import deflection_calibration as calibration
from evo_rlt.adapters.lerobot.rebot.deflection_guide import YIELD_NM
from evo_rlt.adapters.lerobot.rebot.manual_control import identify_gravity
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot.position_probe import KP, KD
from tests.rebot.test_official_basic import calibration_rows


def source_files(tmp_path):
    source=tmp_path/'runs'/'measured';source.mkdir(parents=True)
    rows,_=calibration_rows();scales,evidence=identify_gravity(rows,deflection_yield_nm=YIELD_NM)
    binding=dict(policy=calibration.HARDWARE_POLICY,hardware={'model':'same-model','zero':'zero-a'},legacy_gravity_reference_sha256='physical-ref')
    before={'leader':dict(calibration_sha256='zero-a',identity_rounds={'1':['uid-a','uid-a']})}
    summary=dict(plan=dict(recorded_pose=[0.]*7,calibration_contract=binding),error=None,
                 execution_passed=True,final_all_disabled=True,effects=dict(fault=None,
                 capture_verified=True,free_samples=0,calibration=evidence))
    records=[dict(event='paired_gravity_identified',time=100.,scale=scales.tolist(),evidence=evidence)]
    records += [dict(event='bidirectional_sample',**r) for r in rows]
    records += [dict(event='manual_sample',phase='entry_hold',elapsed_s=float(t),physical_deg=[0.]*7,
                     force_proxy_nm=[0.]*6,position_kp=list(KP),position_kd=list(KD),
                     lock_state='LOCKED',guidance_controller='deflection') for t in np.arange(110,118,.02)]
    records += [dict(event='home_verified',result=dict(zero_verified=True)),dict(event='disconnected',ok=True)]
    return source,before,binding,summary,records,scales


def save(source,before,summary,records):
    (source/'preflight.json').write_text(json.dumps(before))
    (source/'summary.json').write_text(json.dumps(summary))
    (source/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in records))


def test_completed_hands_off_calibration_can_be_recomputed_without_hardware(tmp_path):
    source,before,binding,summary,records,expected=source_files(tmp_path)
    save(source,before,summary,records)
    found,_=calibration.reuse(source,before,[0.]*7,runs_root=source.parent,now=200.,expected_contract=binding)
    assert np.array_equal(found,expected) and found[1]==1.


def test_native_transition_label_does_not_discard_a_complete_locked_hold(tmp_path):
    source,before,binding,summary,records,_=source_files(tmp_path)
    entry=[r for r in records if r['event']=='manual_sample']
    entry[0]['lock_state']='NATIVE'
    save(source,before,summary,records)
    calibration.reuse(source,before,[0.]*7,runs_root=source.parent,now=200.,expected_contract=binding)
    # NATIVE later in the hold is not a transition and remains a rejection.
    entry[10]['lock_state']='NATIVE';save(source,before,summary,records)
    with pytest.raises(CommandRejected,match='entry hold'):
        calibration.reuse(source,before,[0.]*7,runs_root=source.parent,now=200.,expected_contract=binding)


def test_legacy_binding_uses_physical_reference_not_code_or_test_pose():
    source=dict(policy='deflection-native-shoulder-v1',sha256={
        calibration.GRAVITY_REFERENCE_PATH:'physical-ref','controller':'old-code','test-pose':'old-pose'})
    expected=dict(policy=calibration.HARDWARE_POLICY,hardware={'model':'same'},
        legacy_gravity_reference_sha256='physical-ref')
    assert calibration.binding_matches(source,expected)
    source['sha256'].update(controller='new-code',**{'test-pose':'new-pose'})
    assert calibration.binding_matches(source,expected)
    source['sha256'][calibration.GRAVITY_REFERENCE_PATH]='different-model-or-zero'
    assert not calibration.binding_matches(source,expected)
    assert not calibration.binding_matches({},expected)


def test_age_pose_and_code_audit_metadata_do_not_expire_good_data(tmp_path):
    source,before,binding,summary,records,expected=source_files(tmp_path)
    summary['plan']['calibration_contract']['source_audit']={'python':'old-code'}
    save(source,before,summary,records)
    found,_=calibration.reuse(source,before,[12.]*7,runs_root=source.parent,
        now=100.+366*86400,expected_contract=dict(binding,source_audit={'python':'new-code'}))
    np.testing.assert_array_equal(found,expected)


def test_reuse_cannot_silently_switch_to_lower_yield_or_damping(tmp_path):
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    source,before,binding,summary,records,_=source_files(tmp_path)
    save(source,before,summary,records)
    with pytest.raises(CommandRejected,match='profile changed'):
        calibration.reuse(source,before,[0.]*7,runs_root=source.parent,now=200.,expected_contract=binding,
                          yield_nm=LIGHT_YIELD_NM,guide_kd=LIGHT_KD)


def test_completed_lighter_profile_reuses_its_own_budgets_and_damping(tmp_path):
    from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_YIELD_NM,LIGHT_KD
    source,before,binding,summary,records,_=source_files(tmp_path)
    scale,evidence=identify_gravity([r for r in records if r['event']=='bidirectional_sample'],
                                    deflection_yield_nm=LIGHT_YIELD_NM)
    summary['plan'].update(yield_torque_proxy_nm=LIGHT_YIELD_NM.tolist(),position_kd=LIGHT_KD.tolist())
    summary['effects']['calibration']=evidence
    records[0].update(scale=scale.tolist(),evidence=evidence)
    entry=[r for r in records if r['event']=='manual_sample']
    for r in entry:r['position_kd']=LIGHT_KD.tolist()
    entry[0]['lock_state']='NATIVE'
    save(source,before,summary,records)
    found,proof=calibration.reuse(source,before,[0.]*7,runs_root=source.parent,now=200.,expected_contract=binding,
                                yield_nm=LIGHT_YIELD_NM,guide_kd=LIGHT_KD)
    assert np.array_equal(found,scale)
    assert proof['2']['force_budget_limit_nm']==1.125
    assert proof['3']['force_budget_limit_nm']==pytest.approx(1.35)


@pytest.mark.parametrize('change',[
    'device','zero','model','error','fault','capture','enabled','free_samples',
    'raw_hand_sample','home','disconnect','reused','future','missing_version',
    'raw_tamper','force_margin','hold_gap','non_native_gain'])
def test_changed_failed_or_unobserved_sources_cannot_replace_calibration(tmp_path,change):
    source,before,binding,summary,records,_=source_files(tmp_path)
    current=copy.deepcopy(before);expected=copy.deepcopy(binding);now=200.;reference=[0.]*7
    if change=='device':current['leader']['identity_rounds']['1']=['other','other']
    elif change=='zero':current['leader']['calibration_sha256']='changed'
    elif change=='model':expected['hardware']['model']='changed'
    elif change=='error':summary['error']='failed cleanup'
    elif change=='fault':summary['effects']['fault']='software stop'
    elif change=='capture':summary['effects']['capture_verified']=False
    elif change=='enabled':summary['final_all_disabled']=False
    elif change=='free_samples':summary['effects']['free_samples']=1
    elif change=='raw_hand_sample':records.append(dict(event='manual_sample',phase='free_guidance'))
    elif change=='home':records[-2]['result']['zero_verified']=False
    elif change=='disconnect':records[-1]['ok']=False
    elif change=='reused':records.append(dict(event='local_calibration_reused'))
    elif change=='future':now=99.
    elif change=='missing_version':summary['plan'].pop('calibration_contract')
    elif change=='raw_tamper':
        for r in records:
            if r['event']=='bidirectional_sample' and r['axis']==2:
                r['target'][2]+=.01
    else:
        entry=[r for r in records if r['event']=='manual_sample']
        if change=='force_margin':entry[100]['force_proxy_nm'][1]=1.6
        elif change=='hold_gap':entry[100]['elapsed_s']+=.3
        elif change=='non_native_gain':entry[100]['position_kp'][1]=15.
    save(source,before,summary,records)
    with pytest.raises(CommandRejected):
        calibration.reuse(source,current,reference,runs_root=source.parent,now=now,expected_contract=expected)
