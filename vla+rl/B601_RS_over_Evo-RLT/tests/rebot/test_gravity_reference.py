"""Reference binding and virtual-work invariants; no live devices."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.gravity_reference import (
    GravityFrame, REFERENCE, load_gravity_reference,
)
from tests.rebot.test_registered_homing import registry  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def binding(registry):
    model = registry/'model.urdf'
    model.write_text('synthetic model bytes; not hardware')
    data = json.loads((ROOT/REFERENCE).read_text())
    data['urdf_sha256'] = hashlib.sha256(model.read_bytes()).hexdigest()
    path = registry/REFERENCE
    path.write_text(json.dumps(data))
    return registry, path, data, model


def verify_fixture(binding):
    root, path, data, model = binding
    arm = data['roles']['leader']
    arm.update(verified=True, sign=[1,-1,1,-1,1,1], offset_deg=[0,30,0,-5,0,180])
    document = dict(schema='evo-rlt.gravity-reference-validation.v2',role='leader',validated=True,
        contact_free_verified=True,urdf_sha256=data['urdf_sha256'],
        zero_reference_sha256=data['zero_reference_sha256'],motor_identities=arm['motor_identities'],
        calibration_sha256=arm['calibration_sha256'],sign=list(arm['sign']),offset_deg=list(arm['offset_deg']),
        method='Synthetic unit-test reference; not physical validation',payload_description='Synthetic empty tool',
        coordinate_samples=[dict(motor_deg=[x]*6,model_deg=(np.array(arm['sign'])*x+arm['offset_deg']).tolist()) for x in (-3,0,3)])
    evidence = root/'docs/synthetic_gravity_reference.json'
    evidence.parent.mkdir(exist_ok=True)
    evidence.write_text(json.dumps(document))
    arm['evidence'] = dict(path='../../docs/synthetic_gravity_reference.json',
                           sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())
    path.write_text(json.dumps(data))
    return evidence, document


def test_frame_changes_both_coordinates_and_torque_with_virtual_work():
    frame = GravityFrame((1,-1,1,-1,1,1),(10,30,-5,5,0,180))
    motor = np.array([.1,.2,-.3,.4,.2,-.1])  # radians, independent analytic potential
    def potential(q):
        model = frame.model_radians(np.rad2deg(q))
        return np.sum(np.arange(1,7)*(1-np.cos(model)))
    q_model = frame.model_radians(np.rad2deg(motor))
    expected = frame.motor_torque(np.arange(1,7)*np.sin(q_model))
    gradient = []
    for index in range(6):
        delta = np.zeros(6); delta[index]=1e-7
        gradient.append((potential(motor+delta)-potential(motor-delta))/2e-7)
    np.testing.assert_allclose(expected,gradient,atol=2e-8)


@pytest.mark.parametrize('sign,offset', [([1]*5,[0]*6),([1]*5+[0],[0]*6),
    ([1]*5+[True],[0]*6),([1]*6,[0]*5+[float('nan')]),([1]*6,[0]*5+['0'])])
def test_invalid_frame_rejected(sign,offset):
    with pytest.raises(ValueError):GravityFrame(tuple(sign),tuple(offset))


def test_new_encoder_zero_does_not_implicitly_commission_urdf_reference(binding):
    root,path,data,model=binding
    with pytest.raises(ValueError,match='unverified'):
        load_gravity_reference('leader',model,root=root)


def test_verified_identity_bound_evidence_loads_explicit_frame(binding):
    verify_fixture(binding)
    root,path,data,model=binding
    frame=load_gravity_reference('leader',model,root=root)
    assert frame.sign==(1.,-1.,1.,-1.,1.,1.)
    assert frame.offset_deg==(0.,30.,0.,-5.,0.,180.)


@pytest.mark.parametrize('change',['zero','urdf','motor','calibration','joint_order','evidence_hash','contact','frame','missing_evidence'])
def test_stale_or_unvalidated_reference_cannot_reach_live_gravity(binding,change):
    evidence,document=verify_fixture(binding)
    root,path,data,model=binding;arm=data['roles']['leader']
    if change=='zero':data['zero_reference_sha256']='0'*64
    elif change=='urdf':data['urdf_sha256']='0'*64
    elif change=='motor':arm['motor_identities']=dict(arm['motor_identities'],**{'1':'0'*16})
    elif change=='calibration':arm['calibration_sha256']='0'*64
    elif change=='joint_order':arm['model_joint_order'].reverse()
    elif change=='evidence_hash':arm['evidence']['sha256']='0'*64
    elif change=='missing_evidence':arm['evidence']=None
    else:
        if change=='contact':document['contact_free_verified']=False
        else:document['offset_deg'][1]=0.
        evidence.write_text(json.dumps(document))
        arm['evidence']['sha256']=hashlib.sha256(evidence.read_bytes()).hexdigest()
    path.write_text(json.dumps(data))
    with pytest.raises((ValueError,TypeError,OSError)):
        load_gravity_reference('leader',model,root=root)


def test_pure_audit_never_queries_hardware_and_reports_hypotheses(monkeypatch):
    pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot import gravity_audit as mod
    monkeypatch.setattr(mod,'read_only_health',lambda *a,**k:pytest.fail('CAN query in pure audit'))
    result=mod.audit_gravity(contact='load-bearing')
    assert result['motor_enable_or_motion_sent'] is False
    assert result['physical_reference_verified'] is False
    assert result['gravity_execution_ready'] is False
    assert result['measurement']=='synthetic_hardware_zero'
    assert len(result['hypotheses']['identity_frame_model_torque_nm'])==6
    assert any('Contact/support' in reason for reason in result['blockers'])


def test_read_only_audit_uses_disabled_feedback_without_owner_or_torque(monkeypatch):
    pytest.importorskip('lerobot_robot_seeed_b601')
    from contextlib import nullcontext
    from evo_rlt.adapters.lerobot.rebot import gravity_audit as mod
    calls=[]
    monkeypatch.setattr(mod,'require_hardware_available',lambda operation:calls.append(operation))
    monkeypatch.setattr(mod,'control_locks',lambda:nullcontext())
    monkeypatch.setattr(mod,'read_only_health',lambda arm:dict(blockers=[],samples=[
        {i:dict(position_deg=float(i)) for i in range(1,8)}]))
    result=mod.audit_gravity(hardware=True,contact='load-bearing')
    assert calls==['read_only'] and result['motor_physical_deg']==list(range(1,8))
    assert result['motor_enable_or_motion_sent'] is False and not result['gravity_execution_ready']


def test_clearing_trial_suspension_cannot_skip_reference_before_owner_creation(monkeypatch):
    pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot import session as mod
    from evo_rlt.adapters.lerobot.rebot import RebotFollowerConfig, RebotLeaderConfig
    from evo_rlt.adapters.lerobot.rebot.manual import load_trial
    data = load_trial(); data['execution_suspended']=False
    monkeypatch.setattr(mod,'load_trial',lambda:data)
    monkeypatch.setattr(mod,'PairController',lambda *a,**k:pytest.fail('Owner composition before reference validation'))
    with pytest.raises(ValueError,match='unverified'):
        mod.RebotSession(RebotFollowerConfig(),RebotLeaderConfig(),manual_mode='trial')


def test_a_boolean_and_hash_cannot_replace_direction_samples(binding):
    evidence,document=verify_fixture(binding)
    root,path,data,model=binding
    document['coordinate_samples']=[]
    evidence.write_text(json.dumps(document))
    data['roles']['leader']['evidence']['sha256']=hashlib.sha256(evidence.read_bytes()).hexdigest()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='three independent'):
        load_gravity_reference('leader',model,root=root)
