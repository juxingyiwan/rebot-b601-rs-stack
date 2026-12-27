"""Pure-model or disabled-feedback audit. Never constructs a motor owner."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .access import PROJECT_ROOT, control_locks, execution_status, require_hardware_available
from .gravity_reference import load_gravity_reference
from .registered_arm import registration, project_path, read_only_health


def audit_gravity(role='leader', *, hardware=False, contact='unknown'):
    if role not in ('leader','follower') or contact not in ('unknown','load-bearing','clear'):
        raise ValueError('Unknown role or contact condition')
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig, gravity
    arm = registration(role)
    config = SeeedB601RSFollowerConfig(port=arm['interface'], cameras={})
    model_file = Path(config.gravity_urdf_path).resolve()
    model = gravity.load_dynamics_model(urdf_path=str(model_file))
    joints = [j for j in model.joints if j.jtype in ('revolute','continuous')]
    if [j.name for j in joints] != [f'joint{i}' for i in range(1,7)]:
        raise ValueError('Unexpected gravity model joint order')
    indices = [j.q_idx for j in joints]
    measured = np.zeros(7)
    health = None
    if hardware:
        require_hardware_available('read_only')
        with control_locks():
            health = read_only_health(arm)
        measured = np.array([health['samples'][-1][str(i) if str(i) in health['samples'][-1] else i]['position_deg']
                             for i in range(1,8)])
    zero_file = project_path(PROJECT_ROOT, PROJECT_ROOT/'configs/hardware', arm['zero_reference'])
    zero = json.loads(zero_file.read_text())
    old = np.array([math.degrees(zero['registers_before'][role][str(i)]['mechPos']) for i in range(1,8)])

    def raw_model(degrees):
        q = np.zeros(model.nq)
        q[indices] = np.deg2rad(degrees[:6])
        result = np.asarray(gravity.compute_generalized_gravity(model=model, q=q))[indices]
        if result.shape != (6,) or not np.isfinite(result).all():
            raise ValueError('Invalid pure-model gravity prediction')
        return result

    identity = raw_model(measured)
    historical = raw_model(measured+old)
    blockers = []
    frame = None
    try:
        frame = load_gravity_reference(role, model_file)
    except (ValueError, OSError, TypeError, KeyError) as exc:
        blockers.append(str(exc))
    if contact != 'clear': blockers.append('Contact/support load must be absent for gravity validation')
    if not hardware: blockers.append('No live disabled feedback was read')
    elif health['blockers']: blockers.extend(health['blockers'])
    if execution_status()['inhibited']: blockers.append('Hardware runtime remains inhibited')
    trial = json.loads((PROJECT_ROOT/'configs/hardware/dual_rebot_supported_teleop.json').read_text())
    if trial.get('execution_suspended') is not False: blockers.append('Manual execution remains suspended')
    pending = json.loads((PROJECT_ROOT/'configs/hardware/dual_rebot_manual_pending.json').read_text())
    if pending.get('commissioned') is not True: blockers.append('Production manual profile is not commissioned')
    return dict(schema='evo-rlt.rebot-gravity-audit.v1',
        generated_at_utc=datetime.now(timezone.utc).isoformat(), role=role,
        diagnostic_completed=True, gravity_execution_ready=not blockers, blockers=blockers,
        measurement='live_disabled_feedback' if hardware else 'synthetic_hardware_zero',
        contact_condition=contact, motor_enable_or_motion_sent=False,
        motor_physical_deg=measured.tolist(),
        model_file=str(model_file), urdf_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
        zero_reference_sha256=hashlib.sha256(zero_file.read_bytes()).hexdigest(),
        physical_reference_verified=frame is not None,
        model_link_masses_kg={name:link.mass for name,link in model.links.items()},
        model_gripper_coordinate_assumption='Both URDF prismatic jaw coordinates held at zero',
        hypotheses=dict(warning='Uncalibrated mathematical comparisons, never motor torque commands',
            identity_frame_model_torque_nm=identity.tolist(),
            prezero_motor_frame_model_torque_nm=historical.tolist(),
            difference_nm=(historical-identity).tolist(),
            prezero_motor_offset_deg=old.tolist()),
        disabled_health=health,
        limits='This audit cannot validate payload, gravity compensation, friction or manual stability')
