"""EnvironmentBackend adapter bridging RUA's shared wholepath contracts to B601-RS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import threading
import time
from typing import Any

import numpy as np

from uni_robot_agent.services.environment.contracts import (
    ArmCommand,
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    JointCommand,
    JointTarget,
    NativeCommand,
    PathCommand,
    PoseCommand,
    RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

from ..config import ARM_JOINTS, DIRECTIONS, StationConfig
from ..hardware.protocol import B601HardwareProtocol, HardwareSnapshot, MotionReceipt
from ..safety import CoordinatedTarget
from ..kinematics import (
    B601Kinematics,
    gripper_deg_to_opening,
    opening_to_gripper_deg,
    physical_deg_to_urdf_rad,
    pose_to_matrix,
)

ARM_NAME = "follower"
_DIRECTIONS_ARR = np.asarray(DIRECTIONS, dtype=np.float64)


class RebotB601Adapter:
    """Implements EnvironmentBackend + PathBackend for a single B601-RS arm."""

    def __init__(
        self,
        hardware: B601HardwareProtocol,
        cfg: StationConfig,
        *,
        episode_id: str,
        motion: bool = False,
    ) -> None:
        self.hardware = hardware
        self.cfg = cfg
        self.episode_id = episode_id
        self.motion = motion
        self.kinematics = B601Kinematics(tcp=cfg.tcp, limits_deg=cfg.limits_deg)
        self.limits = np.asarray(cfg.limits_deg, dtype=np.float64)
        self.steps = 0
        self.version = 0
        self.ended = False
        self.gripper_command_opening: float | None = None
        self._outcome: dict[str, Any] | None = None
        self._lock = threading.RLock()

        has_cal = cfg.cameras.has_calibration
        self._camera_names: tuple[str, ...] = tuple(cfg.cameras.specs())
        self.description = EnvironmentDescription(
            arms=[
                ArmDescription(
                    name=ARM_NAME,
                    control_frame="grasp_site",
                    grasp_site_description=(
                        "Configured TCP relative to nominal B601-RS gripper_end; "
                        "see kinematic_calibration metadata"
                    ),
                    rotation_radius_m=cfg.tcp.rotation_radius_m,
                    joint_names=list(ARM_JOINTS),
                    control=ArmControlCapabilities(
                        commands=["pose", "joints"],
                        pose_solver="native",
                        rotation="full",
                        gripper="continuous",
                        joint_preview=True,
                    ),
                )
            ],
            cameras=[
                CameraDescription(
                    name=name,
                    role=cfg.cameras.role_for(name),
                    has_depth=False,
                    has_calibration=has_cal,
                )
                for name in self._camera_names
            ],
            control_frequency_hz=float(cfg.motion.hz),
            max_episode_steps=cfg.motion.max_steps,
            action_binding="rebot_b601_joint",
            observation_interval_steps=30,
            metadata={
                "motion_execution": "wholepath",
                "physical_hardware": not hardware.is_fake,
                "fake": hardware.is_fake,
                "motion_enabled": motion,
                "robot_id": cfg.robot_id,
                "can_channel": cfg.can_channel,
                "task_id": cfg.task_id,
                "policy_frame_mode": cfg.policy_frame_mode,
                "urdf_sha256": self.kinematics.urdf_sha256,
                "joint_kinematics": {ARM_NAME: self.kinematics.joint_description()},
                "kinematic_calibration": "calibrated" if has_cal else "nominal_only",
                "physical_success_verifier": "operator",
                "finish_statuses": ["success", "failure", "give_up"],
                "normalized_opening_tolerance": float(cfg.motion.normalized_opening_tolerance),
                "motion_profiles": {
                    "standard": {"max_step_m": 0.04, "position_tolerance_m": 0.015, "orientation_tolerance_rad": 0.08},
                    "approach": {"max_step_m": 0.03, "position_tolerance_m": 0.010, "orientation_tolerance_rad": 0.05},
                    "precision": {"max_step_m": 0.015, "position_tolerance_m": 0.006, "orientation_tolerance_rad": 0.04},
                },
            },
        )

    def _build_state(self, snap: HardwareSnapshot) -> EnvironmentState:
        measured = np.asarray(snap.physical_deg, dtype=np.float64)
        q_rad = physical_deg_to_urdf_rad(measured[:6])
        pose = self.kinematics.fk_pose(q_rad)
        opening = gripper_deg_to_opening(float(measured[6]))
        cmd_opening = opening if self.gripper_command_opening is None else self.gripper_command_opening
        arm_metadata: dict[str, Any] = {
            "gripper_opening_measured": True,
            "physical_motor_deg": [float(v) for v in measured],
        }
        env_metadata: dict[str, Any] = {
            "physical_hardware": not self.hardware.is_fake,
            "feedback_fresh": True,
        }
        if self.hardware.fault_reason:
            env_metadata["fault_reason"] = self.hardware.fault_reason
        return EnvironmentState(
            arms={
                ARM_NAME: ArmState(
                    control_pose=pose,
                    joints=[float(v) for v in q_rad],
                    gripper=opening,
                    gripper_command=cmd_opening,
                    metadata=arm_metadata,
                )
            },
            state_version=self.version,
            native_steps=self.steps,
            ended=self.ended,
            metadata=env_metadata,
        )

    def read_state(self) -> EnvironmentState:
        return self._build_state(self.hardware.read_state())

    def capture(
        self,
        cameras: list[str] | None = None,
        *,
        high_resolution: bool = False,
    ) -> CapturedObservation:
        del high_resolution
        selected = list(self._camera_names) if cameras is None else list(cameras)
        if not selected or len(set(selected)) != len(selected) or any(name not in self._camera_names for name in selected):
            raise RequestRejected(f"Unknown, empty, or duplicate camera selection: {selected}")
        snap, frames = self.hardware.observe(selected)
        state = self._build_state(snap)
        cal_status = {"status": "available"} if self.cfg.cameras.has_calibration else {
            "status": "unavailable",
            "reason": "Pure-RGB mode without camera extrinsics",
        }
        return CapturedObservation(
            episode_id=self.episode_id,
            state_version=self.version,
            captured_at=float(snap.captured_wall_s or time.time()),
            state=state.model_dump(mode="json"),
            cameras={name: CameraFrame(np.asarray(frames[name]), calibration=cal_status) for name in selected},
            terminated=self.ended,
        )

    def _check_motion_ready(self) -> StepReceipt | None:
        if not self.motion:
            raise RequestRejected("Observation-only environment; motion is disabled")
        if self.ended:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": "native_end"},
                execution_outcome="none",
                stop_confirmed=True,
            )
        if self.hardware.shutdown_requested.is_set() or self.hardware.fault_reason is not None:
            return StepReceipt(
                accepted=False,
                state=self.read_state(),
                diagnostics={"reason": self.hardware.fault_reason or "shutdown_requested"},
                execution_outcome="none",
                stop_confirmed=self.hardware.shutdown_complete.is_set(),
                requires_operator_recovery=True,
            )
        return None

    def _finish_receipt(self, receipt: MotionReceipt, extra_diag: dict[str, Any]) -> StepReceipt:
        if receipt.ok:
            self.steps += max(1, receipt.ticks)
            self.version += 1
            if self.steps >= self.cfg.motion.max_steps:
                self.ended = True
                extra_diag = {**extra_diag, "episode_step_budget_exhausted": True}
            return StepReceipt(
                accepted=True,
                state=self.read_state(),
                diagnostics={**extra_diag, **receipt.diagnostics, "ticks": receipt.ticks, "duration_s": round(receipt.duration_s, 4)},
                execution_outcome=None,
                stop_confirmed=receipt.stop_confirmed,
            )
        return StepReceipt(
            accepted=False,
            state=self.read_state(),
            diagnostics={**extra_diag, **receipt.diagnostics, "reason": receipt.reason or "execution_failed"},
            execution_outcome=receipt.execution_outcome or "unknown",
            stop_confirmed=receipt.stop_confirmed,
            requires_operator_recovery=receipt.requires_operator_recovery,
        )

    def _require_single_arm(self, arms: dict[str, Any]):
        if set(arms) != {ARM_NAME}:
            raise RequestRejected(f"Expected command for arm {ARM_NAME!r}, got {sorted(arms)}")
        return arms[ARM_NAME]

    def step_path(self, command: PathCommand) -> StepReceipt:
        with self._lock:
            blocked = self._check_motion_ready()
            if blocked is not None:
                return blocked
            arm_cmd = self._require_single_arm(command.arms)
            if isinstance(arm_cmd, JointTarget):
                if len(arm_cmd.joints) != 6:
                    raise RequestRejected("Expected 6 URDF arm joints for JointTarget")
                grip_deg = opening_to_gripper_deg(arm_cmd.gripper)
                self.gripper_command_opening = float(arm_cmd.gripper)
                receipt = self.hardware.hold(command.min_duration_s, gripper_deg=grip_deg)
                return self._finish_receipt(receipt, {"execution": "wholepath_joint_hold", "reason": "completed"})

            snap = self.hardware.read_state()
            start_q = physical_deg_to_urdf_rad(snap.physical_deg[:6])
            grip_deg = opening_to_gripper_deg(arm_cmd.gripper)
            plan = self.kinematics.plan_cartesian_path(
                start_q,
                pose_to_matrix(arm_cmd.pose),
                gripper_deg=grip_deg,
                max_segments=command.max_segments,
                segment_m=command.segment_m,
                pos_tol_m=self.cfg.motion.ik_pos_tol_m,
                rot_tol_rad=self.cfg.motion.ik_rot_tol_rad,
                max_joint_jump_rad=self.cfg.motion.max_segment_joint_jump_rad,
            )
            if not plan.ok:
                return StepReceipt(
                    accepted=False,
                    state=self._build_state(snap),
                    diagnostics={
                        "reason": "planning_rejected",
                        "planning_error": plan.reason,
                        "failed_waypoint": plan.failed_waypoint,
                        "pos_error_m": round(plan.max_pos_error_m, 5),
                        "rot_error_rad": round(plan.max_rot_error_rad, 5),
                        "details": plan.details or {},
                    },
                    execution_outcome="none",
                    stop_confirmed=True,
                )
            self.gripper_command_opening = float(arm_cmd.gripper)
            receipt = self.hardware.execute_joint_trajectory(plan.waypoints_physical_deg)
            return self._finish_receipt(
                receipt,
                {
                    "execution": "wholepath",
                    "reason": "completed",
                    "max_ik_pos_error_m": round(plan.max_pos_error_m, 5),
                    "max_ik_rot_error_rad": round(plan.max_rot_error_rad, 5),
                },
            )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        arm_cmd = self._require_single_arm(command.arms)
        return self.step_path(PathCommand(arms={ARM_NAME: arm_cmd}, max_segments=24, segment_m=0.05))

    def step_joints(self, command: JointCommand) -> StepReceipt:
        with self._lock:
            blocked = self._check_motion_ready()
            if blocked is not None:
                return blocked
            arm_cmd = self._require_single_arm(command.arms)
            if len(arm_cmd.joints) != 6:
                raise RequestRejected("Expected 6 URDF joint targets")
            q_rad = np.asarray(arm_cmd.joints, dtype=np.float64)
            if not self.kinematics.in_arm_limits(q_rad):
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": "planning_rejected", "planning_error": "joint_limits_exceeded"},
                    execution_outcome="none",
                    stop_confirmed=True,
                )
            from ..kinematics import urdf_rad_to_physical_deg

            target_phys = np.concatenate((urdf_rad_to_physical_deg(q_rad), [opening_to_gripper_deg(arm_cmd.gripper)]))
            self.gripper_command_opening = float(arm_cmd.gripper)
            receipt = self.hardware.execute_joint_trajectory([target_phys])
            return self._finish_receipt(receipt, {"execution": "joints", "reason": "completed"})

    def step_native(self, command: NativeCommand) -> StepReceipt:
        """Accept a 7D recorded-scale target (ready for future Hybrid policy bindings)."""
        with self._lock:
            blocked = self._check_motion_ready()
            if blocked is not None:
                return blocked
            raw = np.asarray(command.values, dtype=np.float64)
            if raw.shape != (7,) or not np.isfinite(raw).all():
                raise RequestRejected("Expected 7 finite recorded-scale motor values")
            phys = raw * _DIRECTIONS_ARR
            if np.any(phys < self.limits[:, 0]) or np.any(phys > self.limits[:, 1]):
                return StepReceipt(
                    accepted=False,
                    state=self.read_state(),
                    diagnostics={"reason": "planning_rejected", "planning_error": "joint_limits_exceeded"},
                    execution_outcome="none",
                    stop_confirmed=True,
                )
            self.gripper_command_opening = gripper_deg_to_opening(float(phys[6]))
            receipt = self.hardware.execute_joint_trajectory([phys])
            return self._finish_receipt(receipt, {"execution": "native", "reason": "completed"})

    def validate_commands(self, commands: Sequence[Any], mode: str) -> None:
        del mode
        for cmd in commands:
            if not isinstance(cmd, (PathCommand, PoseCommand, JointCommand, NativeCommand)):
                raise RequestRejected(f"Unsupported command type: {type(cmd).__name__}")

    def preview_joints(self, commands: Sequence[JointCommand]) -> dict[str, Any]:
        if not commands or any(not isinstance(cmd, JointCommand) for cmd in commands):
            raise RequestRejected("B601 joint preview requires non-empty JointCommand entries")
        from ..kinematics import urdf_rad_to_physical_deg

        snap = self.hardware.read_state()
        cur_phys = np.asarray(snap.physical_deg, dtype=np.float64).copy()
        speeds = np.array(
            [self.cfg.motion.arm_speed_deg_s] * 6 + [self.cfg.motion.gripper_speed_deg_s],
            dtype=np.float64,
        )
        dt = 1.0 / float(self.cfg.motion.hz)
        trajectory: list[dict[str, Any]] = []
        requested_trajectory: list[dict[str, Any]] = []
        for index, cmd in enumerate(commands):
            arm_cmd = self._require_single_arm(cmd.arms)
            if len(arm_cmd.joints) != 6:
                raise RequestRejected("Expected 6 URDF arm joints for preview")
            q_req = np.asarray(arm_cmd.joints, dtype=np.float64)
            if not np.isfinite(q_req).all() or not self.kinematics.in_arm_limits(q_req):
                raise RequestRejected("Preview joint target exceeds safe arm limits")
            grip_req = float(arm_cmd.gripper)
            target_phys = np.concatenate((urdf_rad_to_physical_deg(q_req), [opening_to_gripper_deg(grip_req)]))
            applied_phys, _ = CoordinatedTarget(cur_phys, target_phys, speeds).advance(dt)
            cur_phys = applied_phys
            req_pose = self.kinematics.fk_pose(q_req)
            app_pose = self.kinematics.fk_pose(physical_deg_to_urdf_rad(applied_phys[:6]))
            app_opening = gripper_deg_to_opening(float(applied_phys[6]))
            requested_trajectory.append({
                ARM_NAME: {
                    "index": index,
                    "position": list(req_pose.position),
                    "quaternion_wxyz": list(req_pose.quaternion),
                    "gripper_opening": grip_req,
                    "gripper_closed": bool(grip_req < 0.5),
                }
            })
            trajectory.append({
                ARM_NAME: {
                    "index": index,
                    "position": list(app_pose.position),
                    "quaternion_wxyz": list(app_pose.quaternion),
                    "gripper_opening": grip_req,
                    "gripper_applied_opening": app_opening,
                    "gripper_closed": bool(grip_req < 0.5),
                }
            })
        return {
            "trajectory": trajectory,
            "requested_trajectory": requested_trajectory,
            "interpretation": (
                "Nominal B601-RS grasp-site FK of slew-limited joint targets assuming perfect "
                "tracking. No contact, self-clearance, collision, or task-outcome prediction."
            ),
        }

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._outcome is not None:
                return self._outcome
            self.ended = True
            stop_info: dict[str, Any]
            if not self.motion:
                stop_info = {"status": "not_required", "physical_stop_guaranteed": False}
            elif self.hardware.is_fake or threading.current_thread() is threading.main_thread():
                report = self.hardware.safe_shutdown(f"finish:{reason}")
                stop_info = self._format_stop(report)
            else:
                # Delegate real main-thread homing/disable to hosting.py (SIGALRM requirement).
                self.hardware.shutdown_requested.set()
                completed = self.hardware.shutdown_complete.wait(timeout=self.cfg.shutdown.home_timeout_s + 20.0)
                if completed and self.hardware.shutdown_report is not None:
                    stop_info = self._format_stop(self.hardware.shutdown_report)
                else:
                    stop_info = {"status": "unknown", "reason": "shutdown_wait_timeout", "physical_stop_guaranteed": False}
            self._outcome = {
                "task_success": None,
                "physical_task_evaluated": False,
                "completion_claim": status,
                "reason": reason,
                "stop": stop_info,
                "physical_hardware": not self.hardware.is_fake,
                "robot_id": self.cfg.robot_id,
                "retryable": False,
                "native_steps": self.steps,
            }
            return self._outcome

    @staticmethod
    def _format_stop(report) -> dict[str, Any]:
        ok = (report.disable in ("verified_mode0", "not_required")) and not report.errors
        return {
            "status": "confirmed_idle" if ok else "unknown",
            "physical_stop_guaranteed": ok,
            **asdict(report),
        }

    def close(self) -> None:
        if self.hardware.is_fake or threading.current_thread() is threading.main_thread():
            self.hardware.close()
        else:
            self.hardware.shutdown_requested.set()
