"""Pure-NumPy kinematics, DLS inverse kinematics, and wholepath planning for B601-RS.

Embeds the nominal B601-RS base_link -> gripper_end URDF chain (zero external assets or
SciPy dependency) with an explicit configurable flange-to-grasp TCP transform.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

@dataclass(frozen=True)
class Pose:
    """Cartesian pose with XYZ position (m) and WXYZ quaternion."""
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]


from .config import ARM_JOINTS, GRIPPER_MAX_DEG, PHYSICAL_LIMITS_DEG, TcpConfig

B601_URDF_SHA256 = "2012b5aa3b58878109cb9e3c5deef919a87bd09a67d561662b2904a30dd4397e"

# Exact base_link -> gripper_end nominal URDF chain (joint name, xyz, rpy, local axis).
_CHAIN: tuple[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float] | None,
    ],
    ...,
] = (
    ("joint1", (-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("joint2", (0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("joint3", (-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("joint4", (0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("joint5", (0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("joint6", (0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), (0.0, 0.0, -1.0)),
    ("j_gripper_end", (0.0, 0.0, 0.16621), (3.1416, -1.5708, 0.0), None),
)



def rotation_exp(vector: np.ndarray) -> np.ndarray:
    """SO(3) exponential map for axis-angle vectors in radians."""
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape[-1:] != (3,) or not np.isfinite(vec).all():
        raise ValueError("Expected finite axis-angle vectors of length 3")
    x, y, z = np.moveaxis(vec, -1, 0)
    zero = np.zeros_like(x)
    skew = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*vec.shape[:-1], 3, 3)
    angle = np.linalg.norm(vec, axis=-1)[..., None, None]
    return (
        np.eye(3)
        + np.sinc(angle / np.pi) * skew
        + 0.5 * (np.sinc(angle / (2.0 * np.pi)) ** 2) * (skew @ skew)
    )


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    """SO(3) logarithm map returning a 3D rotation vector in radians."""
    rot = np.asarray(rotation, dtype=np.float64)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise ValueError("Expected finite 3x3 rotation matrix")
    cos_angle = float(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cos_angle)
    skew = rot - rot.T
    vee = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64) * 0.5
    if angle < 1e-7:
        return vee
    if abs(math.pi - angle) < 1e-4:
        sym = (rot + np.eye(3)) * 0.5
        axis_idx = int(np.argmax(np.diag(sym)))
        axis = np.zeros(3, dtype=np.float64)
        axis[axis_idx] = math.sqrt(max(sym[axis_idx, axis_idx], 0.0))
        if axis[axis_idx] > 1e-9:
            for j in range(3):
                if j != axis_idx:
                    axis[j] = sym[axis_idx, j] / axis[axis_idx]
        norm = float(np.linalg.norm(axis))
        if norm > 1e-12:
            return axis / norm * angle
    return vee * (angle / math.sin(angle))


def rpy_xyz_to_rot(rpy: Sequence[float]) -> np.ndarray:
    """Fixed-axis XYZ rotation R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    rx = rotation_exp(np.array([roll, 0.0, 0.0]))
    ry = rotation_exp(np.array([0.0, pitch, 0.0]))
    rz = rotation_exp(np.array([0.0, 0.0, yaw]))
    return rz @ ry @ rx


def rot_to_rpy_xyz(rot: np.ndarray) -> tuple[float, float, float]:
    """Inverse of R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r = np.asarray(rot, dtype=np.float64)
    sin_p = float(np.clip(-r[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    if abs(math.cos(pitch)) > 1e-7:
        roll = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        yaw = 0.0
    return (roll, pitch, yaw)


def rot_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a unit wxyz quaternion."""
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def quat_wxyz_to_rot(quat: Sequence[float]) -> np.ndarray:
    """Convert a wxyz quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Expected finite wxyz quaternion of length 4")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Quaternion cannot be zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(pose: Pose) -> np.ndarray:
    """Convert a contract Pose (metres, wxyz) to a 4x4 homogeneous transform."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_wxyz_to_rot(pose.quaternion)
    mat[:3, 3] = pose.position
    return mat


def matrix_to_pose(mat: np.ndarray) -> Pose:
    """Convert a 4x4 homogeneous transform to a contract Pose (metres, wxyz)."""
    pos = np.asarray(mat[:3, 3], dtype=np.float64)
    return Pose(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        quaternion=rot_to_quat_wxyz(mat[:3, :3]),
    )


def pose_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (translation_error_m, rotation_error_rad) between two 4x4 poses."""
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rot_vec = rotation_log(a[:3, :3].T @ b[:3, :3])
    return dp, float(np.linalg.norm(rot_vec))


def make_transform(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rpy_xyz_to_rot(rpy)
    mat[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return mat


def physical_deg_to_urdf_rad(arm_deg: Sequence[float]) -> np.ndarray:
    """Convert 6 physical follower arm motor degrees to URDF joint radians (1:1)."""
    arr = np.asarray(arm_deg, dtype=np.float64)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError("Expected 6 finite physical arm motor degrees")
    return np.deg2rad(arr)


def urdf_rad_to_physical_deg(q_rad: Sequence[float]) -> np.ndarray:
    """Convert 6 URDF joint radians to physical follower arm motor degrees (1:1)."""
    arr = np.asarray(q_rad, dtype=np.float64)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError("Expected 6 finite URDF joint radians")
    return np.rad2deg(arr)


def opening_to_gripper_deg(opening: float, *, max_deg: float = GRIPPER_MAX_DEG) -> float:
    """Map normalized opening [0=closed, 1=open] to physical gripper motor degrees."""
    if not math.isfinite(opening) or not 0.0 <= opening <= 1.0:
        raise ValueError(f"Gripper opening must be within [0, 1], got {opening}")
    return float(opening * max_deg)


def gripper_deg_to_opening(deg: float, *, max_deg: float = GRIPPER_MAX_DEG) -> float:
    """Map physical gripper motor degrees to clamped normalized opening [0, 1]."""
    if not math.isfinite(deg):
        raise ValueError(f"Gripper degrees must be finite, got {deg}")
    return float(np.clip(deg / max_deg, 0.0, 1.0))


@dataclass(frozen=True)
class IKResult:
    ok: bool
    joints_rad: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    iterations: int
    reason: str | None = None


@dataclass(frozen=True)
class PathPlan:
    ok: bool
    waypoints_physical_deg: tuple[np.ndarray, ...]
    waypoints_urdf_rad: tuple[np.ndarray, ...]
    max_pos_error_m: float
    max_rot_error_rad: float
    reason: str | None = None
    failed_waypoint: int | None = None
    details: dict | None = None


class B601Kinematics:
    """Forward/inverse kinematics and Cartesian path planner for B601-RS."""

    def __init__(
        self,
        *,
        tcp: TcpConfig | None = None,
        limits_deg: Sequence[tuple[float, float]] = PHYSICAL_LIMITS_DEG,
    ) -> None:
        self.tcp = tcp or TcpConfig()
        self.t_flange_from_grasp = make_transform(self.tcp.offset_xyz_m, self.tcp.offset_rpy_rad)
        self.limits_deg = np.asarray(limits_deg, dtype=np.float64)
        if self.limits_deg.shape != (7, 2) or not np.isfinite(self.limits_deg).all():
            raise ValueError("Expected 7 finite (low, high) motor limit pairs")

        self.q_low = np.deg2rad(self.limits_deg[:6, 0])
        self.q_high = np.deg2rad(self.limits_deg[:6, 1])

        self._chain: list[tuple[np.ndarray, int | None, np.ndarray | None]] = []
        joint_index = 0
        for _name, xyz, rpy, axis in _CHAIN:
            origin = make_transform(xyz, rpy)
            if axis is None:
                self._chain.append((origin, None, None))
            else:
                unit_axis = np.asarray(axis, dtype=np.float64)
                unit_axis = unit_axis / np.linalg.norm(unit_axis)
                self._chain.append((origin, joint_index, unit_axis))
                joint_index += 1
        self._urdf_sha256 = B601_URDF_SHA256

    @property
    def urdf_sha256(self) -> str:
        return self._urdf_sha256

    def _forward_frames(self, q_rad: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        pose = np.eye(4, dtype=np.float64)
        joint_positions: list[np.ndarray] = []
        joint_axes: list[np.ndarray] = []
        for origin, index, axis in self._chain:
            pose = pose @ origin
            if index is not None and axis is not None:
                joint_positions.append(pose[:3, 3].copy())
                joint_axes.append((pose[:3, :3] @ axis).copy())
                rot_inc = rotation_exp(q_rad[index] * axis)
                pose = pose.copy()
                pose[:3, :3] = pose[:3, :3] @ rot_inc
        return pose @ self.t_flange_from_grasp, joint_positions, joint_axes

    def fk_flange(self, q_rad: Sequence[float]) -> np.ndarray:
        """Return base_link -> nominal gripper_end 4x4 transform."""
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected 6 finite URDF joint radians")
        pose = np.eye(4, dtype=np.float64)
        for origin, index, axis in self._chain:
            pose = pose @ origin
            if index is not None and axis is not None:
                pose = pose.copy()
                pose[:3, :3] = pose[:3, :3] @ rotation_exp(q[index] * axis)
        return pose

    def fk(self, q_rad: Sequence[float]) -> np.ndarray:
        """Return base_link -> grasp_site (TCP) 4x4 transform."""
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected 6 finite URDF joint radians")
        tcp_pose, _, _ = self._forward_frames(q)
        return tcp_pose

    def fk_pose(self, q_rad: Sequence[float]) -> Pose:
        return matrix_to_pose(self.fk(q_rad))

    def jacobian(self, q_rad: Sequence[float]) -> np.ndarray:
        """Return the 6x6 geometric Jacobian [linear_vel; angular_vel] in base frame."""
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected 6 finite URDF joint radians")
        tcp_pose, positions, axes = self._forward_frames(q)
        p_ee = tcp_pose[:3, 3]
        jac = np.zeros((6, 6), dtype=np.float64)
        for idx in range(6):
            axis = axes[idx]
            jac[:3, idx] = np.cross(axis, p_ee - positions[idx])
            jac[3:, idx] = axis
        return jac

    def in_arm_limits(self, q_rad: np.ndarray, *, tol: float = 1e-6) -> bool:
        return bool(np.all(q_rad >= self.q_low - tol) and np.all(q_rad <= self.q_high + tol))

    def solve_ik(
        self,
        target_mat: np.ndarray,
        seed_q_rad: Sequence[float],
        *,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.02,
        max_joint_jump_rad: float | None = None,
        max_iters: int = 80,
        damping: float = 1e-2,
        rot_weight: float = 0.3,
    ) -> IKResult:
        """Solve bounded analytical-Jacobian damped least-squares IK with limit projection."""
        target = np.asarray(target_mat, dtype=np.float64)
        seed = np.asarray(seed_q_rad, dtype=np.float64)
        if (
            target.shape != (4, 4)
            or seed.shape != (6,)
            or not np.isfinite(target).all()
            or not np.isfinite(seed).all()
        ):
            raise ValueError("Invalid IK target or seed")

        q = np.clip(seed.copy(), self.q_low, self.q_high)
        lam = damping
        eye6 = np.eye(6, dtype=np.float64)
        weights = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], dtype=np.float64)

        def _error(q_cur: np.ndarray) -> tuple[np.ndarray, float, float, float]:
            cur = self.fk(q_cur)
            e_pos = target[:3, 3] - cur[:3, 3]
            e_rot = cur[:3, :3] @ rotation_log(cur[:3, :3].T @ target[:3, :3])
            err = np.concatenate((e_pos, e_rot))
            w_err = weights * err
            cost = float(np.dot(w_err, w_err))
            return err, cost, float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))

        err, cost, pos_err, rot_err = _error(q)
        if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
            jump_ok = max_joint_jump_rad is None or float(np.max(np.abs(q - seed))) <= max_joint_jump_rad
            return IKResult(jump_ok, q, pos_err, rot_err, 0, None if jump_ok else "joint_jump_exceeded")

        iters = 0
        for step_idx in range(1, max_iters + 1):
            iters = step_idx
            jac = self.jacobian(q)
            wj = weights[:, None] * jac
            we = weights * err
            lhs = wj.T @ wj + lam * eye6
            rhs = wj.T @ we
            try:
                dq = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                dq = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.25:
                dq = dq * (0.25 / max_dq)

            q_trial = np.clip(q + dq, self.q_low, self.q_high)
            err_t, cost_t, pos_t, rot_t = _error(q_trial)
            if cost_t < cost:
                step_moved = float(np.max(np.abs(q_trial - q)))
                q, err, cost, pos_err, rot_err = q_trial, err_t, cost_t, pos_t, rot_t
                lam = max(lam * 0.5, 1e-6)
                if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                    break
                if step_moved < 1e-7:
                    break
            else:
                lam = min(lam * 4.0, 1e3)
                if lam >= 1e3:
                    break

        if pos_err > pos_tol_m or rot_err > rot_tol_rad:
            return IKResult(False, q, pos_err, rot_err, iters, "ik_no_convergence")
        if max_joint_jump_rad is not None and float(np.max(np.abs(q - seed))) > max_joint_jump_rad:
            return IKResult(False, q, pos_err, rot_err, iters, "joint_jump_exceeded")
        return IKResult(True, q, pos_err, rot_err, iters, None)

    def plan_cartesian_path(
        self,
        start_q_rad: Sequence[float],
        target_mat: np.ndarray,
        *,
        gripper_deg: float,
        max_segments: int,
        segment_m: float,
        max_rot_step_rad: float = 0.15,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.02,
        max_joint_jump_rad: float = 0.45,
    ) -> PathPlan:
        """Preflight a straight-line + SLERP TCP path into bounded joint waypoints.

        Never clips targets or returns a partially verified trajectory.
        """
        start_q = np.asarray(start_q_rad, dtype=np.float64)
        target = np.asarray(target_mat, dtype=np.float64)
        grip_lo, grip_hi = float(self.limits_deg[6, 0]), float(self.limits_deg[6, 1])
        if not math.isfinite(gripper_deg) or not (grip_lo <= gripper_deg <= grip_hi):
            return PathPlan(
                False,
                (),
                (),
                0.0,
                0.0,
                "gripper_out_of_limits",
                0,
                {"gripper_deg": gripper_deg, "limits": [grip_lo, grip_hi]},
            )
        if not self.in_arm_limits(start_q, tol=0.05):
            return PathPlan(False, (), (), 0.0, 0.0, "start_out_of_limits", 0)

        start_pose = self.fk(start_q)
        dp_total, drot_total = pose_distance(start_pose, target)
        # Enforce bounded segment count for translation; allow finer internal SLERP substeps
        # for pure/large in-place wrist rotation so coaxiality is preserved.
        n_pos = math.ceil(dp_total / max(segment_m, 1e-6)) if dp_total > 1e-6 else 1
        if n_pos > max_segments:
            return PathPlan(
                False,
                (),
                (),
                dp_total,
                drot_total,
                "travel_budget_exceeded",
                None,
                {
                    "translation_m": dp_total,
                    "segment_m": segment_m,
                    "max_segments": max_segments,
                    "required_segments": n_pos,
                },
            )
        n_rot = math.ceil(drot_total / max(max_rot_step_rad, 1e-3)) if drot_total > 1e-6 else 1
        steps = max(1, n_pos, n_rot)

        delta_p = target[:3, 3] - start_pose[:3, 3]
        delta_rotvec = rotation_log(start_pose[:3, :3].T @ target[:3, :3])
        start_grip_deg = float(gripper_deg)

        q_cur = start_q.copy()
        phys_waypoints: list[np.ndarray] = []
        urdf_waypoints: list[np.ndarray] = []
        max_pos_err = 0.0
        max_rot_err = 0.0

        for idx in range(1, steps + 1):
            frac = idx / steps
            wp_mat = np.eye(4, dtype=np.float64)
            wp_mat[:3, 3] = start_pose[:3, 3] + frac * delta_p
            wp_mat[:3, :3] = start_pose[:3, :3] @ rotation_exp(frac * delta_rotvec)

            res = self.solve_ik(
                wp_mat,
                q_cur,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                max_joint_jump_rad=max_joint_jump_rad,
            )
            if not res.ok:
                return PathPlan(
                    False,
                    (),
                    (),
                    max(max_pos_err, res.pos_error_m),
                    max(max_rot_err, res.rot_error_rad),
                    res.reason,
                    idx,
                    {
                        "waypoint_index": idx,
                        "total_waypoints": steps,
                        "pos_error_m": res.pos_error_m,
                        "rot_error_rad": res.rot_error_rad,
                        "ik_iterations": res.iterations,
                    },
                )
            max_pos_err = max(max_pos_err, res.pos_error_m)
            max_rot_err = max(max_rot_err, res.rot_error_rad)
            q_cur = res.joints_rad
            arm_deg = urdf_rad_to_physical_deg(q_cur)
            phys_waypoints.append(np.concatenate((arm_deg, [start_grip_deg])))
            urdf_waypoints.append(q_cur.copy())

        return PathPlan(
            True,
            tuple(phys_waypoints),
            tuple(urdf_waypoints),
            max_pos_err,
            max_rot_err,
        )

    def plan_front_retreat(
        self,
        start_physical_deg: Sequence[float],
        *,
        forward_limit_m: float = 0.50,
        clearance_m: float = 0.03,
        step_deg: float = 5.0,
    ) -> tuple[np.ndarray, ...]:
        """Plan an inward arm-only retreat before safe_zero if gripper_end exceeds +X limit.

        Front-retreat anti-smash semantics: pulls back into ``forward_limit_m - clearance_m``
        without increasing +X excursion. Returns 6-arm waypoints in physical degrees.
        """
        arm_start = np.asarray(start_physical_deg[:6], dtype=np.float64)
        if arm_start.shape != (6,) or not np.isfinite(arm_start).all():
            raise ValueError("Expected 6 finite arm motor degrees")

        def _stage1_peak_x(arm_deg: np.ndarray) -> float:
            stage1_end = arm_deg.copy()
            for j in (0, 3, 4, 5):
                stage1_end[j] = 0.0
            peak = float(self.fk_flange(physical_deg_to_urdf_rad(arm_deg))[0, 3])
            for step in range(1, 21):
                probe = arm_deg + (stage1_end - arm_deg) * (step / 20.0)
                x_probe = float(self.fk_flange(physical_deg_to_urdf_rad(probe))[0, 3])
                if x_probe > peak:
                    peak = x_probe
            return peak

        safe_x = forward_limit_m - clearance_m
        x_start = float(self.fk_flange(physical_deg_to_urdf_rad(arm_start))[0, 3])
        if x_start <= safe_x and _stage1_peak_x(arm_start) <= safe_x:
            return ()

        # Retract non-pan joints toward zero while holding shoulder_pan fixed so a
        # laterally extended arm folds inward before Stage 1 sweeps pan toward 0.
        total_span = float(np.max(np.abs(arm_start[1:] if x_start <= safe_x else arm_start)))
        samples = max(2, math.ceil(total_span / max(step_deg, 0.5)))
        waypoints: list[np.ndarray] = []
        best_x = x_start
        for idx in range(1, samples + 1):
            frac = idx / samples
            cand = arm_start.copy()
            cand[1:] = arm_start[1:] * (1.0 - frac)
            x_cur = float(self.fk_flange(physical_deg_to_urdf_rad(cand))[0, 3])
            if x_cur > max(best_x, safe_x) + 0.005:
                if x_start > safe_x:
                    folded = arm_start.copy()
                    folded[[3, 4, 5]] = arm_start[[3, 4, 5]] * (1.0 - frac)
                    x_folded = float(self.fk_flange(physical_deg_to_urdf_rad(folded))[0, 3])
                    if x_folded <= best_x + 0.005:
                        cand, x_cur = folded, x_folded
                    else:
                        raise ValueError(
                            f"Cannot plan inward front retreat without increasing +X excursion "
                            f"(best={best_x:.4f}m, cand={x_cur:.4f}m, folded={x_folded:.4f}m)"
                        )
                else:
                    raise ValueError(
                        f"Cannot plan inward front retreat without exceeding +X bound "
                        f"(safe={safe_x:.4f}m, cand={x_cur:.4f}m)"
                    )
            best_x = min(best_x, x_cur)
            waypoints.append(cand)
            if x_cur <= safe_x and _stage1_peak_x(cand) <= safe_x:
                return tuple(waypoints)
        raise ValueError(
            f"Front retreat did not reach safe +X bound {safe_x:.4f}m (final={best_x:.4f}m)"
        )

    def joint_description(self) -> dict[str, Any]:
        """Return static joint-order, axis, and limit metadata matching piper_x/arx_one."""
        joints = []
        for index, (urdf_name, _xyz, _rpy, axis) in enumerate(_CHAIN[:6]):
            joints.append(
                {
                    "joint_number": index + 1,
                    "state_index": index,
                    "name": ARM_JOINTS[index],
                    "urdf_joint": urdf_name,
                    "axis_xyz": [float(v) for v in axis],
                    "axis_frame": "URDF joint-local frame after joint origin transform",
                    "command_limits_rad": [
                        round(float(self.q_low[index]), 5),
                        round(float(self.q_high[index]), 5),
                    ],
                }
            )
        return {
            "source": "sha256-pinned URDF; controller order and command limits verified against station config",
            "urdf_sha256": self._urdf_sha256,
            "joints": joints,
            "interpretation": (
                "Joint numbers are one-based; state joints[] indices are zero-based. "
                "Axes are joint-local, not world axes or end-effector roll/pitch/yaw controls."
            ),
        }
