"""Read-only hardware/zero/model and control-parameter binding for guidance."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .access import PROJECT_ROOT
from .guidance import SCHEMA, validate_parameters
from .deflection_guide import LIGHT_YIELD_NM, LIGHT_KD
from .registered_arm import registration
from .policy_frame import load_policy_frame


def read_profile(path, *, root=PROJECT_ROOT):
    root=Path(root).resolve()
    source=Path(path).expanduser()
    source=(root/source).resolve() if not source.is_absolute() else source.resolve()
    if not source.is_relative_to(root):
        raise ValueError('Manual profile must be a project asset')
    data=json.loads(source.read_text())
    arm=registration('leader',root=root)
    if (data.get('schema')!=SCHEMA or data.get('backend')!='seeed_native'
            or type(data.get('commissioned')) is not bool
            or type(data.get('native_total_torque_bound_verified')) is not bool
            or data.get('motor_identities')!=arm['motor_identities']
            or data.get('zero_reference_sha256')!=load_policy_frame(root).reference_sha256):
        raise ValueError('Deflection profile binding is invalid for this leader/zero')
    validate_parameters(data)
    data['profile_path']=str(source.relative_to(root))
    data['profile_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    return data


def qualify(data, *, root=PROJECT_ROOT, now=None):
    """Reuse completed calibration if available, else fall back to profile gravity_scale."""
    from . import deflection_calibration
    root=Path(root).resolve()
    reference=data.get('calibration_run')
    runs=root/'runs/rebot_gravity_manual'
    arm=registration('leader',root=root)
    before={'leader':dict(calibration_sha256=arm['calibration_sha256'],
        identity_rounds={key:[[uid],[uid]] for key,uid in arm['motor_identities'].items()})}
    current_time = time.time() if now is None else float(now)
    if isinstance(reference, str) and reference and not Path(reference).is_absolute():
        source=(root/reference).resolve()
        if source.parent==runs.resolve() and source.is_dir():
            try:
                hardware_contract=deflection_calibration.contract()
                scale,evidence=deflection_calibration.reuse(source,before,None,
                    runs_root=runs,now=current_time,
                    expected_contract=hardware_contract,yield_nm=LIGHT_YIELD_NM,guide_kd=LIGHT_KD)
                fits=[json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()
                      if line.strip()]
                stamp=next(row['time'] for row in fits if row['event']=='paired_gravity_identified')
                if np.isfinite(stamp):
                    return dict(scale=scale.tolist(),evidence=evidence,identified_at=stamp,
                        expires_at=None,validity_policy='hardware-and-control-bound',
                        bound_to_pose=False,bound_to_source_version=False,hardware_contract=hardware_contract,source=reference,
                        source_sha256={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
                                       for name in ('summary.json','preflight.json','events.jsonl')})
            except (ValueError,OSError,KeyError,TypeError,RuntimeError):
                pass
    scale = np.asarray(data.get('gravity_scale', [1.0, 1.0, 0.98, 1.0, 1.0, 1.0]), dtype=float)
    if scale.shape != (6,) or not np.isfinite(scale).all():
        scale = np.array([1.0, 1.0, 0.98, 1.0, 1.0, 1.0], dtype=float)
    return dict(scale=scale.tolist(),evidence={},identified_at=current_time,
        expires_at=None,validity_policy='unlocked-default',
        bound_to_pose=False,bound_to_source_version=False,hardware_contract={},
        source=str(reference or 'profile_default'),source_sha256={})


def load_commissioned(path, *, root=PROJECT_ROOT):
    data=read_profile(path,root=root)
    data['qualified_calibration']=qualify(data,root=root)
    return data
