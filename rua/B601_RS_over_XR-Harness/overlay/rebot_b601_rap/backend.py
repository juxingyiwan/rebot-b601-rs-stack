"""Self-contained in-process ReBot B601-RS hardware + kinematics backend for RAP v3."""
from __future__ import annotations

from dataclasses import asdict
import io
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from .constants import B601_ARM_NAME
from .hw.config import ARM_JOINTS, StationConfig, load_station_config
from .hw.driver import RealB601Hardware
from .hw.fake import FakeB601Hardware as FakeHardware
from .hw.kinematics import (
    B601Kinematics,
    Pose,
    gripper_deg_to_opening,
    opening_to_gripper_deg,
    physical_deg_to_urdf_rad,
    pose_to_matrix,
    urdf_rad_to_physical_deg,
)
from .hw.protocol import B601HardwareProtocol, HardwareSnapshot, MotionReceipt


class B601BackendError(RuntimeError):
    """Structured error raised by B601LocalBackend."""

    def __init__(self, message: str, *, code: str = "backend_error") -> None:
        super().__init__(message)
        self.code = code


def _encode_rgb_png(frame: np.ndarray) -> bytes:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class B601LocalBackend:
    """Owns the B601-RS hardware driver, kinematics, and safety lifecycle directly in-process."""

    def __init__(
        self,
        cfg: StationConfig,
        *,
        fake: bool = False,
        allow_motion: bool = False,
        operator_authorized: bool = False,
        episode_id: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.fake = bool(fake)
        self.allow_motion = bool(allow_motion)
        self.operator_authorized = bool(operator_authorized)
        self.motion_enabled = bool(self.allow_motion and (self.fake or self.operator_authorized))
        self.episode_id = episode_id or f"xr-b601-{time.strftime('%Y%m%d-%H%M%S')}"

        self.kinematics = B601Kinematics(tcp=cfg.tcp, limits_deg=cfg.limits_deg)
        self.hardware: B601HardwareProtocol = (
            FakeHardware(cfg) if self.fake else RealB601Hardware(cfg)
        )
        self._camera_names: tuple[str, ...] = tuple(cfg.cameras.specs())
        self._lock = threading.RLock()
        self._closed = False
        self._ended = False
        self._version = 0
        self._steps = 0
        self._gripper_cmd: float | None = None
        self._info: dict[str, Any] = {}

        # Open observation (CAN identity, disabled health, firmware limits, cameras)
        self.hardware.open_observation()
        try:
            if self.allow_motion:
                if not self.fake and not self.operator_authorized:
                    raise B601BackendError(
                        "Real B601 motion requires --operator-authorized",
                        code="operator_not_authorized",
                    )
                self.hardware.enable()
        except BaseException:
            try:
                self.hardware.close()
            except Exception:
                pass
            raise

        self.refresh_info()

    @classmethod
    def from_config_path(
        cls,
        config_path: str | Path,
        *,
        fake: bool = False,
        allow_motion: bool = False,
        operator_authorized: bool = False,
        episode_id: str | None = None,
    ) -> "B601LocalBackend":
        cfg = load_station_config(config_path)
        return cls(
            cfg,
            fake=fake,
            allow_motion=allow_motion,
            operator_authorized=operator_authorized,
            episode_id=episode_id,
        )

    @property
    def info(self) -> dict[str, Any]:
        return self._info

    def refresh_info(self) -> dict[str, Any]:
        lifecycle = "active"
        if self._closed or self._ended:
            lifecycle = "finished"
        elif self.hardware.fault_reason or self.hardware.shutdown_requested.is_set():
            lifecycle = "failed"
        self._info = {
            "episode_id": self.episode_id,
            "lifecycle": lifecycle,
            "task": self.cfg.task,
            "environment": {
                "control_frequency_hz": float(self.cfg.motion.hz),
                "max_episode_steps": int(self.cfg.motion.max_steps),
                "cameras": [
                    {
                        "name": name,
                        "role": self.cfg.cameras.role_for(name),
                        "has_depth": False,
                        "has_calibration": bool(self.cfg.cameras.has_calibration),
                    }
                    for name in self._camera_names
                ],
                "metadata": {
                    "physical_hardware": not self.hardware.is_fake,
                    "fake": self.hardware.is_fake,
                    "motion_enabled": self.motion_enabled,
                    "robot_id": self.cfg.robot_id,
                    "can_channel": self.cfg.can_channel,
                    "task_id": self.cfg.task_id,
                    "fault_reason": self.hardware.fault_reason,
                },
            },
        }
        return self._info

    def _format_state(self, snap: HardwareSnapshot) -> dict[str, Any]:
        measured = np.asarray(snap.physical_deg, dtype=np.float64)
        q_rad = physical_deg_to_urdf_rad(measured[:6])
        pose = self.kinematics.fk_pose(q_rad)
        opening = gripper_deg_to_opening(float(measured[6]))
        cmd_opening = opening if self._gripper_cmd is None else self._gripper_cmd
        return {
            "arms": {
                B601_ARM_NAME: {
                    "control_pose": {
                        "position": [float(v) for v in pose.position],
                        "quaternion": [float(v) for v in pose.quaternion],
                    },
                    "joints": [float(v) for v in q_rad],
                    "gripper": float(opening),
                    "gripper_command": float(cmd_opening),
                    "metadata": {
                        "gripper_opening_measured": True,
                        "physical_motor_deg": [float(v) for v in measured],
                        "temperature_max_c": float(snap.temperature_max_c),
                    },
                }
            },
            "state_version": self._version,
            "native_steps": self._steps,
            "ended": self._ended,
            "metadata": {
                "physical_hardware": not self.hardware.is_fake,
                "fault_reason": self.hardware.fault_reason,
            },
        }

    def latest_snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.hardware.read_state()
            return {
                "episode_id": self.episode_id,
                "captured_at": float(snap.captured_wall_s or time.time()),
                "source_current_state_version": self._version,
                "state": self._format_state(snap),
                "images": {},
            }

    def capture(self, *, cameras: list[str] | None = None, high_resolution: bool = True) -> dict[str, Any]:
        del high_resolution
        selected = list(self._camera_names) if cameras is None else list(cameras)
        if not selected or any(c not in self._camera_names for c in selected):
            raise B601BackendError(f"Invalid camera list: {selected}", code="invalid_cameras")
        with self._lock:
            snap, frames = self.hardware.observe(selected)
            images = {name: _encode_rgb_png(frames[name]) for name in selected}
            return {
                "episode_id": self.episode_id,
                "captured_at": float(snap.captured_wall_s or time.time()),
                "source_current_state_version": self._version,
                "state": self._format_state(snap),
                "images": images,
            }

    def _finish_motion(self, receipt: MotionReceipt, diag: dict[str, Any]) -> dict[str, Any]:
        if receipt.ok:
            self._steps += max(1, int(receipt.ticks))
            self._version += 1
            if self._steps >= self.cfg.motion.max_steps:
                self._ended = True
                diag = {**diag, "episode_step_budget_exhausted": True}
            snap = self.hardware.read_state()
            return {
                "feedback": {
                    "accepted": True,
                    **diag,
                    **receipt.diagnostics,
                    "ticks": int(receipt.ticks),
                    "duration_s": round(float(receipt.duration_s), 4),
                    "stop_confirmed": bool(receipt.stop_confirmed),
                },
                "snapshot": {
                    "episode_id": self.episode_id,
                    "captured_at": float(snap.captured_wall_s or time.time()),
                    "source_current_state_version": self._version,
                    "state": self._format_state(snap),
                    "images": {},
                },
            }
        snap = self.hardware.read_state()
        return {
            "feedback": {
                "accepted": False,
                "reason": receipt.reason or "execution_failed",
                "execution_outcome": receipt.execution_outcome or "unknown",
                "stop_confirmed": bool(receipt.stop_confirmed),
                "requires_operator_recovery": bool(receipt.requires_operator_recovery),
                **diag,
                **receipt.diagnostics,
            },
            "snapshot": {
                "episode_id": self.episode_id,
                "captured_at": float(snap.captured_wall_s or time.time()),
                "source_current_state_version": self._version,
                "state": self._format_state(snap),
                "images": {},
            },
        }

    def preview_joints(self, q_rad_seq: Any, gripper: float) -> dict[str, Any]:
        """Dry-run joint-limit validation without sending any command to hardware."""
        with self._lock:
            q_rad = np.asarray(q_rad_seq, dtype=np.float64)
            ok = bool(q_rad.shape == (6,) and np.isfinite(q_rad).all() and self.kinematics.in_arm_limits(q_rad))
            grip_deg = opening_to_gripper_deg(float(gripper))
            grip_lo, grip_hi = float(self.cfg.limits_deg[6][0]), float(self.cfg.limits_deg[6][1])
            if ok and not (grip_lo <= grip_deg <= grip_hi):
                return {"ok": False, "reason": "gripper_out_of_limits", "planned_waypoints": 0}
            return {
                "ok": ok,
                "reason": "" if ok else "joint_limits_exceeded",
                "planned_waypoints": 1 if ok else 0,
            }

    def preview_path(
        self,
        position: list[float] | tuple[float, ...],
        quaternion_wxyz: list[float] | tuple[float, ...],
        *,
        gripper: float,
        max_segments: int = 24,
        segment_m: float = 0.05,
    ) -> dict[str, Any]:
        """Dry-run Cartesian SLERP + DLS IK preflight from measured state (zero motion)."""
        with self._lock:
            target_pose = Pose(
                position=tuple(float(v) for v in position),
                quaternion=tuple(float(v) for v in quaternion_wxyz),
            )
            grip_deg = opening_to_gripper_deg(float(gripper))
            snap = self.hardware.read_state()
            start_q = physical_deg_to_urdf_rad(snap.physical_deg[:6])
            plan = self.kinematics.plan_cartesian_path(
                start_q,
                pose_to_matrix(target_pose),
                gripper_deg=grip_deg,
                max_segments=int(max_segments),
                segment_m=float(segment_m),
                pos_tol_m=self.cfg.motion.ik_pos_tol_m,
                rot_tol_rad=self.cfg.motion.ik_rot_tol_rad,
                max_joint_jump_rad=self.cfg.motion.max_segment_joint_jump_rad,
            )
            out: dict[str, Any] = {
                "ok": bool(plan.ok),
                "reason": "" if plan.ok else str(plan.reason or "planning_rejected"),
                "planned_waypoints": len(plan.waypoints_physical_deg) if plan.ok else 0,
                "pos_error_m": round(float(plan.max_pos_error_m), 5),
                "rot_error_rad": round(float(plan.max_rot_error_rad), 5),
                "position_tolerance_m": float(self.cfg.motion.ik_pos_tol_m),
                "orientation_tolerance_rad": float(self.cfg.motion.ik_rot_tol_rad),
            }
            if not plan.ok:
                if plan.failed_waypoint is not None:
                    out["failed_waypoint"] = int(plan.failed_waypoint)
                if plan.details:
                    out["details"] = dict(plan.details)
            return out

    def step(
        self,
        command: dict[str, Any],
        *,
        expected_state_version: int | None = None,
        capture_observation: bool = True,
    ) -> dict[str, Any]:
        del capture_observation
        with self._lock:
            if not self.motion_enabled:
                raise B601BackendError("Observation-only mode; motion is disabled", code="read_only")
            if self._closed or self._ended:
                raise B601BackendError("Episode has ended", code="episode_ended")
            if self.hardware.fault_reason or self.hardware.shutdown_requested.is_set():
                raise B601BackendError(
                    f"Hardware unavailable: {self.hardware.fault_reason or 'shutdown_requested'}",
                    code="hardware_fault",
                )
            if expected_state_version is not None and int(expected_state_version) != self._version:
                raise B601BackendError(
                    f"stale state_version {expected_state_version} != current {self._version}",
                    code="stale_state",
                )

            kind = str(command.get("kind") or "")
            arms = command.get("arms") or {}
            arm_cmd = arms.get(B601_ARM_NAME)
            if not isinstance(arm_cmd, dict):
                raise B601BackendError(f"Missing arm command for {B601_ARM_NAME!r}", code="invalid_command")

            if kind == "joints":
                q_rad = np.asarray(arm_cmd["joints"], dtype=np.float64)
                if q_rad.shape != (6,) or not np.isfinite(q_rad).all() or not self.kinematics.in_arm_limits(q_rad):
                    return {
                        "feedback": {"accepted": False, "reason": "planning_rejected", "planning_error": "joint_limits_exceeded"},
                        "snapshot": self.latest_snapshot(),
                    }
                grip_opening = float(arm_cmd["gripper"])
                target_phys = np.concatenate((urdf_rad_to_physical_deg(q_rad), [opening_to_gripper_deg(grip_opening)]))
                self._gripper_cmd = grip_opening
                receipt = self.hardware.execute_joint_trajectory([target_phys])
                return self._finish_motion(receipt, {"execution": "joints", "reason": "completed"})

            if kind == "path":
                pose_d = arm_cmd["pose"]
                target_pose = Pose(
                    position=tuple(float(v) for v in pose_d["position"]),
                    quaternion=tuple(float(v) for v in pose_d["quaternion"]),
                )
                grip_opening = float(arm_cmd["gripper"])
                grip_deg = opening_to_gripper_deg(grip_opening)
                snap = self.hardware.read_state()
                start_q = physical_deg_to_urdf_rad(snap.physical_deg[:6])
                plan = self.kinematics.plan_cartesian_path(
                    start_q,
                    pose_to_matrix(target_pose),
                    gripper_deg=grip_deg,
                    max_segments=int(command.get("max_segments", 24)),
                    segment_m=float(command.get("segment_m", 0.05)),
                    pos_tol_m=self.cfg.motion.ik_pos_tol_m,
                    rot_tol_rad=self.cfg.motion.ik_rot_tol_rad,
                    max_joint_jump_rad=self.cfg.motion.max_segment_joint_jump_rad,
                )
                if not plan.ok:
                    return {
                        "feedback": {
                            "accepted": False,
                            "reason": "planning_rejected",
                            "planning_error": plan.reason,
                            "failed_waypoint": plan.failed_waypoint,
                            "pos_error_m": round(plan.max_pos_error_m, 5),
                            "rot_error_rad": round(plan.max_rot_error_rad, 5),
                            "details": plan.details or {},
                        },
                        "snapshot": self.latest_snapshot(),
                    }
                self._gripper_cmd = grip_opening
                receipt = self.hardware.execute_joint_trajectory(plan.waypoints_physical_deg)
                return self._finish_motion(
                    receipt,
                    {
                        "execution": "wholepath",
                        "reason": "completed",
                        "max_ik_pos_error_m": round(plan.max_pos_error_m, 5),
                        "max_ik_rot_error_rad": round(plan.max_rot_error_rad, 5),
                    },
                )

            raise B601BackendError(f"Unsupported command kind: {kind!r}", code="invalid_command")

    def stop(self, reason: str = "rap_stop") -> dict[str, Any]:
        """Cancel any queued motion and latch the current pose without dropping torque."""
        with self._lock:
            return self.hardware.stop(reason)

    def return_home(self, *, gripper_completion: str = "hold") -> dict[str, Any]:
        """Route return_home through the hardware forward-checked safe homing sequence."""
        with self._lock:
            if not self.motion_enabled:
                raise B601BackendError("Observation-only mode; motion is disabled", code="read_only")
            if self._closed or self._ended:
                raise B601BackendError("Episode has ended", code="episode_ended")
            if self.hardware.fault_reason or self.hardware.shutdown_requested.is_set():
                raise B601BackendError(
                    f"Hardware unavailable: {self.hardware.fault_reason or 'shutdown_requested'}",
                    code="hardware_fault",
                )
            receipt = self.hardware.run_safe_home(
                release_gripper=False,
                close_gripper=(gripper_completion == "close"),
                preserve_gripper=(gripper_completion == "hold"),
                phase="return_home",
            )
            if gripper_completion == "close":
                self._gripper_cmd = 0.0
            return self._finish_motion(receipt, {"execution": "return_home", "reason": "completed"})

    def close(self, reason: str = "shutdown") -> dict[str, Any] | None:
        with self._lock:
            if self._closed:
                return None
            self._closed = True
            self._ended = True
            report = None
            try:
                if self.motion_enabled:
                    report = self.hardware.safe_shutdown(reason)
            finally:
                self.hardware.close()
            return asdict(report) if report is not None else None
