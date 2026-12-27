"""Standalone nominal B601 FK for homing only; no CAN or policy dependencies.

Chain extracted from FastWAM's audited robot.urdf. Physical motor degrees and
zero offsets match its EE codec. This does not establish physical TCP calibration.
The FK arithmetic is copied from FastWAM's NumPy URDFKinematics implementation.
"""
import numpy as np


def rotation_exp(vector):
    """SO(3) exponential for axis-angle vectors in radians, including zero."""
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape[-1:] != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected finite axis-angle vectors of length three")
    x, y, z = np.moveaxis(vector, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1)
    skew = skew.reshape(*vector.shape[:-1], 3, 3)
    angle = np.linalg.norm(vector, axis=-1)[..., None, None]
    return (
        np.eye(3)
        + np.sinc(angle / np.pi) * skew
        + 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * (skew @ skew)
    )


_CHAIN = [('joint1', (-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
 ('joint2', (0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
 ('joint3', (-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
 ('joint4', (0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
 ('joint5', (0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
 ('joint6', (0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), (0.0, 0.0, -1.0)),
 ('j_gripper_end', (0.0, 0.0, 0.16621), (3.1416, -1.5708, 0.0), None)]


class B601HomeGeometry:
    """The same base_link -> gripper_end geometry without a FastWAM checkout."""

    def __init__(self):
        self.config = {'base_link': 'base_link',
         'tool_link': 'gripper_end',
         'joint_names': ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'],
         'driver_motor_limits_deg': [[-145, 145],
                                     [0, 170],
                                     [0, 200],
                                     [-80, 90],
                                     [-90, 90],
                                     [-130, 130],
                                     [0, 270]],
         'urdf_sha256': '2012b5aa3b58878109cb9e3c5deef919a87bd09a67d561662b2904a30dd4397e',
         'calibration_status': 'Driver-derived joint mapping and nominal gripper endpoints; '
                               'physical zero, axis, TCP and jaw-width calibration are '
                               'unverified.'}
        self.scale = np.array([1, 1, -1, -1, -1, 1, 6], dtype=float)
        self.offset = np.array([0, 0, 0, 0, 0, 0], dtype=float)
        self.joint_names = tuple(self.config['joint_names'])
        self.chain = []
        for name, xyz, rpy, axis in _CHAIN:
            transform = np.eye(4)
            transform[:3, 3] = xyz
            rotations = rotation_exp(np.eye(3) * np.asarray(rpy)[:, None])
            transform[:3, :3] = rotations[2] @ rotations[1] @ rotations[0]
            if axis is None:
                index = None
            else:
                index = self.joint_names.index(name)
                axis = np.asarray(axis, dtype=float)
                axis /= np.linalg.norm(axis)
            self.chain.append((transform, index, axis))
        self.fk = self

    def __call__(self, joints):
        joints = np.asarray(joints, dtype=np.float64)
        if (
            joints.shape[-1:] != (len(self.joint_names),)
            or not np.isfinite(joints).all()
        ):
            raise ValueError("Expected finite joint vectors in URDF radians")
        pose = np.broadcast_to(np.eye(4), (*joints.shape[:-1], 4, 4)).copy()
        for origin, index, axis in self.chain:
            pose = pose @ origin
            if index is not None:
                pose[..., :3, :3] = pose[..., :3, :3] @ rotation_exp(
                    joints[..., index, None] * axis
                )
        return pose
_DEFAULT_GEOMETRY = None
# Bounds in gripper_end frame from audited B601-RS gripper/jaw STL meshes (meters).
_JAW_MIN_X_M = -0.0886
_JAW_HALF_Z_M = 0.0192
_JAW_CLOSED_HALF_Y_M = 0.0586
_JAW_OPEN_HALF_Y_M = 0.0748
_HOUSING_MIN_X_M = -0.1572
_HOUSING_MAX_X_M = -0.0732
_HOUSING_HALF_Y_M = 0.092
_HOUSING_HALF_Z_M = 0.041


def _default_geometry():
    global _DEFAULT_GEOMETRY
    if _DEFAULT_GEOMETRY is None:
        _DEFAULT_GEOMETRY = B601HomeGeometry()
    return _DEFAULT_GEOMETRY


def end_effector_min_z_m(physical_deg, *, geometry=None):
    """Minimum base_link-frame Z height (m) of gripper jaws and housing."""
    q = np.asarray(physical_deg, dtype=np.float64)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Expected seven finite physical motor angles")
    geom = _default_geometry() if geometry is None else geometry
    pose = geom(np.deg2rad(q[:6]))
    open_frac = float(np.clip(q[6] / 270.0, 0.0, 1.0))
    jaw_y = _JAW_CLOSED_HALF_Y_M + (_JAW_OPEN_HALF_Y_M - _JAW_CLOSED_HALF_Y_M) * open_frac
    points = np.array([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, -jaw_y, -_JAW_HALF_Z_M, 1.0],
        [0.0, -jaw_y, _JAW_HALF_Z_M, 1.0],
        [0.0, jaw_y, -_JAW_HALF_Z_M, 1.0],
        [0.0, jaw_y, _JAW_HALF_Z_M, 1.0],
        [_JAW_MIN_X_M, -jaw_y, -_JAW_HALF_Z_M, 1.0],
        [_JAW_MIN_X_M, -jaw_y, _JAW_HALF_Z_M, 1.0],
        [_JAW_MIN_X_M, jaw_y, -_JAW_HALF_Z_M, 1.0],
        [_JAW_MIN_X_M, jaw_y, _JAW_HALF_Z_M, 1.0],
        [_HOUSING_MIN_X_M, -_HOUSING_HALF_Y_M, -_HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MIN_X_M, -_HOUSING_HALF_Y_M, _HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MIN_X_M, _HOUSING_HALF_Y_M, -_HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MIN_X_M, _HOUSING_HALF_Y_M, _HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MAX_X_M, -_HOUSING_HALF_Y_M, -_HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MAX_X_M, -_HOUSING_HALF_Y_M, _HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MAX_X_M, _HOUSING_HALF_Y_M, -_HOUSING_HALF_Z_M, 1.0],
        [_HOUSING_MAX_X_M, _HOUSING_HALF_Y_M, _HOUSING_HALF_Z_M, 1.0],
    ], dtype=np.float64)
    return float(np.min((pose @ points.T)[2]))


def leader_table_safe_target(physical_deg, *, min_z_m=0.055, lower_shoulder_deg=0.0, geometry=None):
    """Lift shoulder_lift if needed so leader end-effector stays >= min_z_m."""
    target = np.asarray(physical_deg, dtype=np.float64).copy()
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("Expected seven finite physical motor angles")
    geom = _default_geometry() if geometry is None else geometry
    if end_effector_min_z_m(target, geometry=geom) >= min_z_m:
        return target
    lo = max(float(lower_shoulder_deg), 0.0)
    hi = float(target[1])
    if hi <= lo:
        return target
    probe = target.copy()
    probe[1] = lo
    if end_effector_min_z_m(probe, geometry=geom) < min_z_m:
        target[1] = lo
        return target
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        probe[1] = mid
        if end_effector_min_z_m(probe, geometry=geom) >= min_z_m:
            lo = mid
        else:
            hi = mid
    target[1] = lo
    return target
