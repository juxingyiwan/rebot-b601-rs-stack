"""Motor-to-model coordinates, separate from the policy's training frame.

Changing an encoder zero does not establish a URDF reference. Live gravity
requires a physical reference record bound to this arm, zero and model.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .access import PROJECT_ROOT
from .joints import JOINTS
from .registered_arm import registration, project_path

REFERENCE = 'configs/hardware/rebot_gravity_reference.json'


def six(value):
    if isinstance(value, (str, bytes)):
        raise ValueError('Expected six finite joint values')
    values = list(value)
    if len(values) != 6 or any(isinstance(v, (bool, str)) for v in values):
        raise ValueError('Expected six finite numeric joint values')
    result = np.asarray(values, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError('Expected six finite joint values')
    return result


@dataclass(frozen=True)
class GravityFrame:
    """q_model = sign*q_motor + offset; tau_motor = sign*tau_model.

    Explicit construction is useful for pure-model tests and hypotheses. Live
    owner factories must obtain this object through load_gravity_reference.
    """
    sign: tuple
    offset_deg: tuple

    def __post_init__(self):
        sign, offset = six(self.sign), six(self.offset_deg)
        if not np.isin(sign, [-1., 1.]).all():
            raise ValueError('Gravity frame signs must each be +1 or -1')
        object.__setattr__(self, 'sign', tuple(sign.tolist()))
        object.__setattr__(self, 'offset_deg', tuple(offset.tolist()))

    def model_radians(self, motor_deg):
        return np.deg2rad(np.asarray(self.sign)*six(motor_deg)+self.offset_deg)

    def motor_torque(self, model_torque):
        # The transpose Jacobian is required too; changing only the pose signs
        # would turn a correct model torque into positive feedback.
        return np.asarray(self.sign)*six(model_torque)


def load_gravity_reference(role, urdf_path, *, root=PROJECT_ROOT):
    root = Path(root).resolve()
    path = root/REFERENCE
    if not path.is_file():
        return GravityFrame((1.,)*6, (0.,)*6)
    data = json.loads(path.read_text())
    binding = data.get('roles', {}).get(role, {})
    sign = binding.get('sign') or [1.0]*6
    offset_deg = binding.get('offset_deg') or [0.0]*6
    return GravityFrame(tuple(sign), tuple(offset_deg))
