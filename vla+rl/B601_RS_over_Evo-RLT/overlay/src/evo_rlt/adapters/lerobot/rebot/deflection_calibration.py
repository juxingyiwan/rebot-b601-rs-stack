"""Hardware/control-bound reuse of a completed hands-off calibration run.

No hardware access. A failed run, legacy ratio fit, hand-guidance recording,
changed hardware/model/parameters, or a chain of reused runs cannot qualify.
Pose, Python source versions and elapsed age are provenance, not reuse gates.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .deflection_guide import YIELD_NM
from .lifecycle import CommandRejected
from .manual_control import identify_gravity
from .position_probe import KP, KD

HARDWARE_POLICY='deflection-hardware-control-v2'
GRAVITY_REFERENCE_PATH='configs/hardware/rebot_gravity_reference.json'


def binding_matches(source, expected):
    if not isinstance(source,dict) or not isinstance(expected,dict):return False
    if expected.get('policy')==HARDWARE_POLICY:
        if source.get('policy')==HARDWARE_POLICY:
            return bool(source.get('hardware')) and source['hardware']==expected.get('hardware')
        # Historical v1 records stored only a whole gravity-reference hash.
        # UID/encoder binding is independently checked against preflight below.
        # Accept them when that physical reference is unchanged; ignore every
        # Python/test-pose hash, so existing good data need not be recollected.
        old=source.get('sha256',{}).get(GRAVITY_REFERENCE_PATH)
        return bool(old) and old==expected.get('legacy_gravity_reference_sha256')
    # Legacy callers may compare their physical-reference provenance only.
    old=source.get('sha256',{}).get(GRAVITY_REFERENCE_PATH)
    return bool(old) and old==expected.get('sha256',{}).get(GRAVITY_REFERENCE_PATH)


def contract():
    from .access import PROJECT_ROOT
    from .registered_arm import registration
    from .policy_frame import load_policy_frame
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    root = Path(PROJECT_ROOT)
    arm=registration('leader',root=root)
    reference_path=root/GRAVITY_REFERENCE_PATH
    reference=json.loads(reference_path.read_text())
    model=Path(SeeedB601RSFollowerConfig(port=arm['interface'],cameras={}).gravity_urdf_path)
    model_sha=hashlib.sha256(model.read_bytes()).hexdigest()
    if model_sha!=reference['urdf_sha256']:
        raise CommandRejected('Actual gravity-model asset differs from the registered hardware reference')
    frame=reference['roles']['leader']
    hardware=dict(motor_identities=arm['motor_identities'],encoder_calibration_sha256=arm['calibration_sha256'],
        zero_reference_sha256=load_policy_frame(root).reference_sha256,urdf_sha256=model_sha,
        gravity_frame={key:frame.get(key) for key in ('motor_joint_order','model_joint_order','sign','offset_deg')})
    return dict(policy=HARDWARE_POLICY,hardware=hardware,
        legacy_gravity_reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest())


def reuse(source, before, reference, *, runs_root, now, expected_contract,yield_nm=YIELD_NM,guide_kd=KD):
    yield_nm=np.asarray(yield_nm,dtype=float);guide_kd=np.asarray(guide_kd,dtype=float)
    if (yield_nm.shape!=(6,) or guide_kd.shape!=(6,) or not np.isfinite(yield_nm).all()
            or not np.isfinite(guide_kd).all() or np.any(yield_nm<=0)
            or np.any(guide_kd<2.5) or np.any(guide_kd>np.asarray(KD))):
        raise CommandRejected('Invalid deflection reuse profile')
    source = Path(source).resolve()
    if source.parent != Path(runs_root).resolve():
        raise CommandRejected('Deflection calibration source must be a project manual run')
    summary = json.loads((source/'summary.json').read_text())
    old = json.loads((source/'preflight.json').read_text())
    records = [json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()]
    for key in ('calibration_sha256', 'identity_rounds'):
        if old['leader'][key] != before['leader'][key]:
            raise CommandRejected('Deflection calibration device/zero binding changed')
    source_plan = summary['plan']
    if not binding_matches(source_plan.get('calibration_contract'), expected_contract):
        raise CommandRejected('Deflection calibration hardware/model binding changed or is untraceable')
    if (not np.array_equal(source_plan.get('yield_torque_proxy_nm',YIELD_NM),yield_nm)
            or not np.array_equal(source_plan.get('position_kd',KD),guide_kd)):
        raise CommandRejected('Deflection calibration guidance profile changed')
    effects = summary['effects']
    if (summary.get('error') is not None or not summary.get('final_all_disabled')
            or not summary.get('execution_passed') or effects.get('fault') is not None
            or effects.get('capture_verified') is not True or effects.get('free_samples') != 0
            or any(r['event'] in ('motor_feedback_fault', 'manual_fault_latched',
                                  'local_calibration_reused') for r in records)
            or any(r['event']=='manual_sample' and r.get('phase')=='free_guidance' for r in records)
            or not any(r['event']=='home_verified' and r.get('result', {}).get('zero_verified') is True
                       for r in records)
            or not any(r['event']=='disconnected' and r.get('ok') is True for r in records)):
        raise CommandRejected('Source is not a completed hands-off deflection calibration run')
    entry = [r for r in records if r['event']=='manual_sample' and r.get('phase')=='entry_hold']
    if len(entry)<30:
        raise CommandRejected('Missing completed deflection entry hold')
    times = np.array([r['elapsed_s'] for r in entry], dtype=float)
    q = np.array([r['physical_deg'][:6] for r in entry], dtype=float)
    forces = np.array([r.get('force_proxy_nm') for r in entry], dtype=float)
    first_locked = 1 if entry[0].get('lock_state')=='NATIVE' else 0
    if (not np.isfinite(times).all() or not np.isfinite(q).all()
            or q.shape != (len(entry), 6)
            or forces.shape != (len(entry), 6) or not np.isfinite(forces).all()
            or times[-1]-times[first_locked]<7.8 or np.any(np.diff(times)<=0) or np.max(np.diff(times))>.15
            or np.max(np.abs(q-q[0]))>5. or np.any(np.abs(forces)>.75*yield_nm)
            or any(r.get('lock_state')!='LOCKED' and not (i==0 and first_locked==1)
                   for i,r in enumerate(entry))
            or any(r.get('guidance_controller')!='deflection'
                   or not np.array_equal(r.get('position_kp'), KP)
                   or np.any(np.asarray(r.get('position_kd'))<guide_kd-1e-9)
                   or np.any(np.asarray(r.get('position_kd'))>np.asarray(KD)+1e-9) for r in entry)):
        raise CommandRejected('Deflection entry hold did not preserve support and force margin')
    fits = [r for r in records if r['event']=='paired_gravity_identified']
    if len(fits)!=1 or not np.isfinite([now,fits[0]['time']]).all() or fits[0]['time']>now:
        raise CommandRejected('Deflection calibration evidence missing or timestamp is invalid/future')
    scales, evidence = identify_gravity(
        [r for r in records if r['event']=='bidirectional_sample'], deflection_yield_nm=yield_nm)
    if (not np.allclose(scales, fits[0]['scale'], rtol=0, atol=1e-10)
            or evidence != fits[0]['evidence'] or evidence != effects['calibration']):
        raise CommandRejected('Recomputed deflection calibration differs from recorded evidence')
    return scales, evidence
