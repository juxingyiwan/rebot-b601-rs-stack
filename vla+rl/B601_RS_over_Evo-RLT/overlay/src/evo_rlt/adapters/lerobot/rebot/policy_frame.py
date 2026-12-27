"""Keep the trained seven-dimensional frame across a hardware encoder re-zero.

Native B601 observations are physical motor degrees. Native actions use the
driver's direction/scale (including gripper x6). Those two units must not be
treated as interchangeable. Homing and owner processes remain in NEW hardware
coordinates; only the policy/dataset/replay boundary uses the training frame.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .access import PROJECT_ROOT
from .dual_control import SCALE, action_to_physical, physical_to_action, vector
from .registered_arm import registration, project_path


@dataclass(frozen=True)
class PolicyFrame:
    offset_deg: tuple = (0.,) * 7
    reference: str | None = None
    reference_sha256: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'offset_deg', tuple(vector(self.offset_deg)))

    def observation(self, hardware_physical):
        return vector(hardware_physical) + self.offset_deg

    def to_hardware_action(self, training_action):
        return physical_to_action(action_to_physical(training_action) - self.offset_deg)

    def from_hardware_action(self, hardware_action):
        return physical_to_action(action_to_physical(hardware_action) + self.offset_deg)

    def summary(self):
        return dict(schema='evo-rlt.policy-coordinate-frame.v1',
                    reference=self.reference, reference_sha256=self.reference_sha256,
                    hardware_to_training_motor_offset_deg=list(self.offset_deg),
                    observation_units='training-frame physical motor degrees',
                    action_units='training-frame physical motor degrees / driver scale',
                    driver_scale=SCALE.tolist(), state_dim=7, action_dim=7)


def load_policy_frame(root=PROJECT_ROOT, *, apply_zero_offset: bool = True):
    if type(apply_zero_offset) is not bool:
        raise ValueError('apply_zero_offset must be a boolean')
    root=Path(root)
    arms={role:registration(role,root=root) for role in ('follower','leader')}
    refs=[arm.get('zero_reference') for arm in arms.values()]
    if refs==[None,None]:
        return PolicyFrame()  # Historical configurations before hardware re-zero.
    if not all(refs) or refs[0]!=refs[1]:
        raise ValueError('Both registered arms must bind the same encoder-zero record')
    path=project_path(root,root/'configs/hardware',refs[0])
    data=path.read_bytes();record=json.loads(data)
    if (record.get('schema')!='evo-rlt.dual-current-pose-zero.v1'
            or record.get('motor_zero_write_count')!=14
            or record.get('result',{}).get('status')!='zero_written_and_read_back'):
        raise ValueError('Incomplete or unrecognized hardware-zero record')
    for role,arm in arms.items():
        measured=record['result']['health_after'][role]['identity_rounds']
        if any(measured.get(mid)!=[[uid],[uid]] for mid,uid in arm['motor_identities'].items()):
            raise ValueError('Encoder-zero record does not belong to the registered '+role)
    offsets=[]
    for mid in range(1,8):
        value=record['registers_before']['follower'][str(mid)]['mechPos']
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Missing/nonfinite original motor coordinate')
        offsets.append(math.degrees(value))
    return PolicyFrame(tuple(offsets) if apply_zero_offset else (0.0,) * 7,path.relative_to(root).as_posix(),hashlib.sha256(data).hexdigest())
