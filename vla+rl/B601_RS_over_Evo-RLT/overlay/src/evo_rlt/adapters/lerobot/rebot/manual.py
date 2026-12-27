"""Identity-bound manual parameters and native gravity-model validation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .access import PROJECT_ROOT
from .dual_control import ManualProfile
from .registered_arm import registration

PROFILE = 'configs/hardware/dual_rebot_supported_teleop.json'
EXPECTED_KP = (50., 150., 150., 50., 50., 50.)
EXPECTED_KD = (3., 10., 10., 5., 4., 4.)


def load_trial(root=PROJECT_ROOT):
    path = Path(root)/PROFILE
    data = json.loads(path.read_text())
    if 'execution_suspended' in data and type(data['execution_suspended']) is not bool:
        raise ValueError('Trial execution_suspended must be a JSON boolean')
    arm = registration('leader', root=Path(root))
    if (data.get('schema') != 'evo-rlt.b601-supported-teleop-trial.v2'
            or data.get('backend') != 'seeed_native'
            or data.get('damping_backend') != 'motor_internal_mit_kd'
            or type(data.get('native_total_torque_bound_verified')) is not bool
            or data.get('commissioned') is not False
            or data.get('training_eligible') is not False
            or data.get('external_support_required') is not True
            or data.get('zero_reference') != arm.get('zero_reference')
            or data.get('motor_identities') != arm['motor_identities']
            or data.get('calibration_sha256') != arm['calibration_sha256']):
        raise ValueError('Trial identity, calibration or uncommissioned scope is invalid')
    profile = ManualProfile.from_dict(data)
    # Limits below the manufacturer's continuous ratings, not a safety certification.
    if (np.any(np.asarray(profile.feedforward_caps) > [2., 9., 9., 3.5, 2., 2., 1.])
            or profile.damping[6] != 1.5
            or data.get('max_trial_seconds') != 120):
        raise ValueError('Unsupported trial parameters; do not silently widen the commissioning envelope')
    data['profile_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data

def verify_model(config, trial, *, role='leader'):
    model = Path(config.gravity_urdf_path).resolve()
    if hashlib.sha256(model.read_bytes()).hexdigest() != trial['urdf_sha256']:
        raise ValueError('Installed gravity model differs from the audited trial model')
    if config.gravity_compensation:
        raise ValueError('Trial requires the unchanged native position controller')
    from .gravity_reference import load_gravity_reference
    frame = load_gravity_reference(role, model)
    if trial.get('native_total_torque_bound_verified') is not True:
        raise ValueError('Native MIT total torque protection has not been physically verified')
    return frame

