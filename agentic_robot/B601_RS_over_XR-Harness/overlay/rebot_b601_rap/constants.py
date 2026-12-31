"""Canonical ReBot B601-RS device names, frames, tolerances, and pose helpers."""
from __future__ import annotations

import math

ADAPTER_NAME = "rebot_b601"
CLOCK_ID = "runtime:unix"  # Matches rap.runtime auto-installed robot.state clock_id

# Local B601 arm identifier
B601_ARM_NAME = "follower"

# RAP v3 canonical single-arm device IDs (per rap/device_names.py)
ROBOT_INSTANCE = "robot"
ARM_INSTANCE = "arm.right"
GRIPPER_INSTANCE = "hand.gripper.right"
ENV_INSTANCE = "environment"

ARMS = (ARM_INSTANCE,)
GRIPPERS = {GRIPPER_INSTANCE: ARM_INSTANCE}

# Canonical URDF arm joint order
JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
)
JOINT_COUNT = len(JOINT_NAMES)

HOME_JOINTS_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
GRIPPER_MAX_DEG = 270.0

REFERENCE_FRAME = "b601_base"
EEF_FRAME = "b601_grasp_site"

DEFAULT_CONTROL_HZ = 30.0
DEFAULT_HOME_DURATION_S = 5.0
POSITION_TOLERANCE_M = 0.015
ORIENTATION_TOLERANCE_RAD = 0.08
GRIPPER_TOLERANCE = 0.05

DEFAULT_CAMERAS = ("front", "side", "front_low")


def camera_instance_id(name: str) -> str:
    return name if name.startswith("camera.") else f"camera.{name}"


def camera_local_name(instance_id: str) -> str:
    return instance_id.split(".", 1)[1] if instance_id.startswith("camera.") else instance_id


def camera_parent_id(name: str) -> str:
    return ARM_INSTANCE if name == "side" else ROBOT_INSTANCE


def wxyz_to_xyzw(quat: list[float] | tuple[float, ...]) -> list[float]:
    if len(quat) != 4:
        raise ValueError(f"Expected 4 quaternion elements, got {len(quat)}")
    w, x, y, z = (float(v) for v in quat)
    return [x, y, z, w]


def xyzw_to_wxyz(quat: list[float] | tuple[float, ...]) -> list[float]:
    if len(quat) != 4:
        raise ValueError(f"Expected 4 quaternion elements, got {len(quat)}")
    x, y, z, w = (float(v) for v in quat)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12 or not math.isfinite(norm):
        raise ValueError("Quaternion must be finite and non-zero")
    return [w / norm, x / norm, y / norm, z / norm]
