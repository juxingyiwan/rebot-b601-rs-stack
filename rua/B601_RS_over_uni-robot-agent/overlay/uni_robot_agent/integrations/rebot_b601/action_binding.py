"""Model-agnostic joint-space hybrid binding for the single-arm ReBot B601-RS."""

from __future__ import annotations

import numpy as np

from uni_robot_agent.services.actor.contracts import ActorField, ActorProfile, NumericChunk
from uni_robot_agent.services.environment.contracts import StepRequest
from uni_robot_agent.tools.hybrid.adapters.arm_gripper import ArmActionLayout, ArmGripperBinding

from .config import DIRECTIONS, GRIPPER_MAX_DEG, JOINTS, PHYSICAL_LIMITS_DEG
from .kinematics import physical_deg_to_urdf_rad

BINDING_NAME = "rebot_b601_joint"
ARM_NAME = "follower"
POLICY_CAMERAS: tuple[str, ...] = ("front", "side")
_DIRECTIONS = np.asarray(DIRECTIONS, dtype=np.float64)
_ARM_LOW = np.asarray([lo for lo, _ in PHYSICAL_LIMITS_DEG[:6]], dtype=np.float64)
_ARM_HIGH = np.asarray([hi for _, hi in PHYSICAL_LIMITS_DEG[:6]], dtype=np.float64)


def b601_joint_profile(
    cameras: list[str] | tuple[str, ...],
    horizon: int,
    frequency_hz: float,
) -> ActorProfile:
    """Declare the B601-RS physical-state and recorded-target actor contract."""
    return ActorProfile(
        name=BINDING_NAME,
        cameras=list(cameras),
        observation_fields=[
            ActorField(
                name=joint,
                unit="deg",
                semantics="physical_motor_angle",
                frame="b601_hardware_zero",
            )
            for joint in JOINTS
        ],
        action_fields=[
            ActorField(
                name=joint,
                unit="deg",
                semantics="recorded_motor_target_before_driver_scale",
                frame="b601_hardware_zero",
            )
            for joint in JOINTS
        ],
        action_horizon=horizon,
        control_frequency_hz=frequency_hz,
        image_convention="RGB HWC; model preprocessing belongs to the actor backend",
    )


def encode_observation_state(state: dict) -> list[float]:
    """Read exact 7D measured physical motor angles (preserving gripper preload < 0 deg)."""
    arm = state["arms"][ARM_NAME]
    measured = arm.get("metadata", {}).get("physical_motor_deg")
    if not isinstance(measured, (list, tuple)) or len(measured) != 7:
        raise ValueError("B601 actor observations require 7 measured physical_motor_deg values")
    return [float(value) for value in measured]


class RebotB601JointBinding(ArmGripperBinding):
    """Translate recorded-scale 7D B601 actor chunks into safe URDF JointCommands."""

    def __init__(self, *, description, actor_info) -> None:
        self.deferred_capture = "deferred_step_observation" in description.capabilities
        horizon = actor_info.profile.action_horizon
        joint_fields = tuple(JOINTS[:6])
        super().__init__(
            name=BINDING_NAME,
            description=description,
            actor_info=actor_info,
            action_layout={
                ARM_NAME: ArmActionLayout(joints=joint_fields, gripper=JOINTS[6]),
            },
            observation_encoder=encode_observation_state,
            action_kind="joint",
            default_actions=min(16, horizon),
            max_actions=min(32, horizon),
            default_max_chunks=4,
        )

    def decode_prediction(self, prediction, manifest, images, scope):
        if not isinstance(prediction, NumericChunk):
            raise ValueError("rebot_b601_joint requires numeric actor predictions")
        raw = np.asarray(prediction.actions, dtype=np.float64)
        if raw.shape != (self.action_horizon, 7) or not np.isfinite(raw).all():
            raise ValueError(
                f"Expected finite ({self.action_horizon}, 7) B601 action matrix, got {raw.shape}"
            )
        converted_rows: list[list[float]] = []
        gripper_clipped_samples = 0
        for index, row in enumerate(raw):
            phys_deg = row * _DIRECTIONS
            arm_deg = phys_deg[:6]
            if np.any(arm_deg < _ARM_LOW) or np.any(arm_deg > _ARM_HIGH):
                raise ValueError(
                    f"Actor arm target at sample {index} exceeds safe joint limits: "
                    f"{[round(float(v), 2) for v in arm_deg]}"
                )
            q_rad = physical_deg_to_urdf_rad(arm_deg)
            raw_grip_deg = float(phys_deg[6])
            clipped_grip_deg = float(np.clip(raw_grip_deg, 0.0, GRIPPER_MAX_DEG))
            if abs(clipped_grip_deg - raw_grip_deg) > 1e-6:
                gripper_clipped_samples += 1
            opening = float(np.clip(clipped_grip_deg / GRIPPER_MAX_DEG, 0.0, 1.0))
            converted_rows.append([*(float(v) for v in q_rad), opening])

        proposal = super().decode_prediction(
            NumericChunk(actions=converted_rows, evidence=prediction.evidence),
            manifest,
            images,
            scope,
        )
        proposal.raw_actions = raw
        proposal.metadata["gripper_clipped_samples"] = gripper_clipped_samples
        proposal.metadata["recorded_to_driver_scale"] = _DIRECTIONS.tolist()
        return proposal

    def dispatch(self, environment, command, expected_state_version):
        return environment.step(
            StepRequest(
                command=command,
                expected_state_version=expected_state_version,
                capture_observation=not self.deferred_capture,
            )
        )


def create_binding(name, args, description, actor_info):
    """Pure binding factory admitting any compatible B601 joint-space actor service."""
    del args
    environment = description.environment
    if description.integration != "rebot_b601":
        raise ValueError(f"Expected integration 'rebot_b601', got {description.integration!r}")
    if name not in (None, BINDING_NAME):
        raise ValueError(f"Unsupported B601 action binding: {name!r}; expected {BINDING_NAME!r}")
    if not environment.metadata.get("motion_enabled"):
        raise ValueError("Observation-only B601 environment cannot run hybrid actions")
    if len(environment.arms) != 1 or environment.arms[0].name != ARM_NAME:
        raise ValueError("rebot_b601_joint requires exactly one 'follower' arm")
    arm = environment.arms[0]
    if (
        arm.control is None
        or not {"joints", "pose"} <= set(arm.control.commands)
        or arm.control.pose_solver != "native"
        or not arm.control.joint_preview
        or arm.control.rotation != "full"
        or arm.control.gripper != "continuous"
    ):
        raise ValueError("B601 environment must publish joint, pose, and preview capabilities")
    profile = actor_info.profile
    expected = b601_joint_profile(
        POLICY_CAMERAS, profile.action_horizon, environment.control_frequency_hz
    )
    if profile != expected:
        raise ValueError(
            "Actor profile does not match the rebot_b601_joint contract "
            f"(expected cameras={list(POLICY_CAMERAS)}, 7 deg state/action fields at "
            f"{environment.control_frequency_hz} Hz)"
        )
    return RebotB601JointBinding(description=description, actor_info=actor_info)
