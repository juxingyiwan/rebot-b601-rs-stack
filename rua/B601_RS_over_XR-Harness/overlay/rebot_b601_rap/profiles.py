"""RAP v3 device and capability declarations for ReBot B601-RS.

Follows rap.adapters.robodojo.profiles and rap.adapters.desktop.profiles:
all schemas are derived from rap.protocol.declare() and rap.adapters.arm_home.
"""
from __future__ import annotations

from typing import Any

from rap.adapters.arm_home import home_capability
from rap.model import struct
from rap.protocol import declare, rap_pb2 as pb

from .constants import (
    ARM_INSTANCE,
    ARMS,
    DEFAULT_CONTROL_HZ,
    DEFAULT_HOME_DURATION_S,
    EEF_FRAME,
    ENV_INSTANCE,
    GRIPPER_INSTANCE,
    GRIPPER_MAX_DEG,
    GRIPPER_TOLERANCE,
    HOME_JOINTS_RAD,
    JOINT_COUNT,
    JOINT_NAMES,
    ORIENTATION_TOLERANCE_RAD,
    POSITION_TOLERANCE_M,
    REFERENCE_FRAME,
    ROBOT_INSTANCE,
    camera_instance_id,
    camera_parent_id,
)

EEF_FRAME_DESCRIPTION = (
    "Absolute end-effector pose [x, y, z, qx, qy, qz, qw] in metres and XYZW quaternion "
    "in b601_base (nominal B601-RS URDF base frame). This RAP adapter converts XYZW <-> WXYZ transparently at the kinematics boundary. "
    "All Cartesian moves are planned via B601 whole-path SLERP + analytical DLS IK with "
    "fail-closed joint-limit, jump-limit, tracking, and thermal safety checks."
)

GRIPPER_DESCRIPTION = (
    "Normalized gripper opening in [0, 1] where 0=closed (0 deg) and 1=open (270 deg). "
    "Omitting gripper on arm motion retains the last commanded opening. "
    "Closed/reached status does not claim confirmed object grasp."
)


def b601_devices(camera_names: list[str] | tuple[str, ...]) -> list[pb.Device]:
    devices = [
        pb.Device(instance_id=ROBOT_INSTANCE, type="robot"),
        pb.Device(instance_id=ARM_INSTANCE, type="arm", parent_id=ROBOT_INSTANCE),
        pb.Device(instance_id=GRIPPER_INSTANCE, type="hand", parent_id=ARM_INSTANCE),
    ]
    devices[1].semantics.CopyFrom(struct({
        "role": "execution",
        "arm_role": "slave",
        "side": "right",
        "single_arm": True,
        "local_arm": "follower",
        "embodiment": "rebot_b601_rs",
        "dof": JOINT_COUNT,
    }))
    devices[2].semantics.CopyFrom(struct({
        "hand_type": "gripper",
        "actuator": "parallel_gripper",
        "native_range_deg": [0.0, GRIPPER_MAX_DEG],
    }))
    view_map = {
        "front": "primary_front_view",
        "side": "right_wrist_view",
        "front_low": "chassis_front_view",
    }
    for cam in camera_names:
        inst = camera_instance_id(cam)
        dev = pb.Device(instance_id=inst, type="camera", parent_id=camera_parent_id(cam))
        sem = {
            "camera_name": cam,
            "mount": "wrist" if cam == "side" else "workspace",
            "rgb_only": True,
            "calibrated": False,
        }
        if cam in view_map:
            sem["view"] = view_map[cam]
        dev.semantics.CopyFrom(struct(sem))
        devices.append(dev)
    return devices


def b601_capabilities(
    camera_names: list[str] | tuple[str, ...],
    *,
    control_hz: float = DEFAULT_CONTROL_HZ,
    physical_hardware: bool = True,
    motion_enabled: bool = False,
    camera_roles: dict[str, str] | None = None,
) -> list[pb.Capability]:
    control_dt_s = 1.0 / max(float(control_hz), 1.0)
    items: list[pb.Capability] = []

    resource_note = (
        "Single-arm B601-RS station on can0; Runtime serializes all physical "
        "arm/gripper/home/stop writes through the upstream :local_hw safety owner."
    )

    arm_common: dict[str, Any] = {
        "role": "execution",
        "arm_role": "slave",
        "side": "right",
        "single_arm": True,
        "reference_frame": REFERENCE_FRAME,
        "tool_reference": EEF_FRAME,
        "pose_format": "xyz_xyzw",
        "position_unit": "m",
        "angle_unit": "rad",
        "gripper_unit": "normalized_0_1",
        "gripper_semantics": "opening; 0=closed, 1=open",
        "gripper_range": [0.0, 1.0],
        "gripper_out_of_range": "reject",
        "control_interval_s": control_dt_s,
        "coordinate_convention": EEF_FRAME_DESCRIPTION,
        "gripper_feedback": GRIPPER_DESCRIPTION,
        "physical_hardware": physical_hardware,
        "motion_enabled": motion_enabled,
    }

    items.append(declare(
        "arm", ARM_INSTANCE, "state", kind="state",
        summary="B601-RS 6轴关节角、FK末端位姿、夹爪开合度与电机温度遥测",
        semantics={
            **arm_common,
            "joint_names": list(JOINT_NAMES),
            "joint_count": JOINT_COUNT,
            "joint_unit": "rad",
            "max_rate_hz": min(control_hz, 30.0),
        },
    ))

    arm_joints_common = {k: v for k, v in arm_common.items() if k != "position_unit"}
    items.append(declare(
        "arm", ARM_INSTANCE, "move_joints", kind="action",
        summary="按URDF 6轴弧度目标执行B601-RS单臂关节运动（可选同步夹爪开合）",
        semantics={
            **arm_joints_common,
            "joint_names": list(JOINT_NAMES),
            "joint_count": JOINT_COUNT,
            "joint_unit": "rad",
            "joint_order": "same as state.joints_pos",
            "default_completion": "target_reached",
            "collision_checking": False,
            "resource_scope": resource_note,
        },
    ))

    items.append(declare(
        "arm", ARM_INSTANCE, "move_eef", kind="action",
        summary="按末端位姿(xyz+xyzw)经内置DLS IK与SLERP整段轨迹规划执行运动",
        semantics={
            **arm_common,
            "default_cmd_frame": REFERENCE_FRAME,
            "supported_cmd_frames": [REFERENCE_FRAME],
            "default_mode": "wholepath",
            "supported_modes": ["wholepath", "pose"],
            "default_completion": "target_reached",
            "position_tolerance_m": POSITION_TOLERANCE_M,
            "orientation_tolerance_rad": ORIENTATION_TOLERANCE_RAD,
            "planning": "B601 whole-path SLERP + analytical Jacobian DLS IK with joint/jump/thermal fail-closed checks",
            "collision_checking": False,
            "resource_scope": resource_note,
        },
    ))

    home_cap = home_capability(
        ARM_INSTANCE,
        ARMS,
        reference=f"B601-RS hardware_native_zero ({list(HOME_JOINTS_RAD)} rad)",
        duration=DEFAULT_HOME_DURATION_S,
        independent=True,
        opening_tolerance=GRIPPER_TOLERANCE,
    )
    items.append(home_cap)

    items.append(declare(
        "hand", GRIPPER_INSTANCE, "state", kind="state",
        summary="B601-RS 夹爪归一化开合度与原生电机角度状态",
        semantics={
            "hand_type": "gripper",
            "position_unit": "normalized_0_1",
            "range": [0.0, 1.0],
            "native_position_unit": "deg",
            "native_range_deg": [0.0, GRIPPER_MAX_DEG],
            "gripper_feedback": GRIPPER_DESCRIPTION,
            "max_rate_hz": min(control_hz, 30.0),
        },
    ))

    items.append(declare(
        "hand", GRIPPER_INSTANCE, "move_joints", kind="action",
        summary="单独设置B601-RS夹爪开合度([0]=闭合, [1]=全开)，保持当前6轴关节不变",
        semantics={
            "hand_type": "gripper",
            "joint_names": ["gripper"],
            "joint_count": 1,
            "position_unit": "normalized_0_1",
            "range": [0.0, 1.0],
            "default_completion": "target_reached",
            "gripper_feedback": GRIPPER_DESCRIPTION,
            "resource_scope": resource_note,
        },
    ))

    roles = camera_roles or {}
    for cam in camera_names:
        inst = camera_instance_id(cam)
        items.append(declare(
            "camera", inst, "rgb", kind="observation",
            summary=f"B601-RS {cam} 相机纯RGB图像（独立串行抓拍，纯RGB无深度/无外参）",
            semantics={
                "camera_name": cam,
                "role": roles.get(cam, "wrist" if cam == "side" else "workspace"),
                "encoding": "png",
                "resolution": [640, 480],
                "has_depth": False,
                "has_calibration": False,
                "capture_mode": "sequential",
                "max_rate_hz": 5.0,
            },
        ))

    # Note: robot.state, robot.stop, and environment.* are auto-installed by
    # rap.runtime.Runtime and rap.management.install (matching mock/desktop/robodojo).
    items.append(declare(
        "robot", ROBOT_INSTANCE, "return_home", kind="action",
        summary="安全回零至B601-RS原生零位",
        semantics={
            "control_scope": "robot",
            "reference": f"B601-RS hardware_native_zero ({list(HOME_JOINTS_RAD)} rad)",
            "default_duration_s": DEFAULT_HOME_DURATION_S,
            "default_completion": "target_reached",
            "resource_scope": resource_note,
        },
    ))

    cam_instances = [camera_instance_id(c) for c in camera_names]
    for cap in items:
        if cap.kind == "action":
            cap.semantics.update({
                "recording": {
                    "automatic_execute_action": True,
                    "fps": 1.0,
                    "timebase": "wall",
                    "cameras": cam_instances,
                    "keyframes": True,
                    "storage": "rap_server",
                    "sampling": "post_action_snapshot",
                }
            })

    return items
