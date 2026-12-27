"""Typed station configuration and canonical B601-RS hardware constants.

Pure data models only: importing this module never touches CAN, USB, cameras, or drivers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS: tuple[str, ...] = JOINTS[:6]
MOTOR_IDS: tuple[str, ...] = tuple(str(i) for i in range(1, 8))

# Physical motor degrees to recorded/driver command scale: cmd = physical / direction.
DIRECTIONS: tuple[float, ...] = (1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 6.0)

# Safe physical motor bounds (degrees) matching the registered follower baseline.
PHYSICAL_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-145.0, 145.0),
    (-1.0, 170.0),
    (-2.0, 200.0),
    (-80.0, 90.0),
    (-90.0, 90.0),
    (-130.0, 130.0),
    (-1.0, 270.0),
)

GRIPPER_MAX_DEG: float = 270.0
GRIPPER_MIT_TORQUE_LIMIT_NM: float = 3.5
GRIPPER_MIT_HOLD_TORQUE_LIMIT_NM: float = 1.0

FIRMWARE_LIMIT_TORQUE_NM: dict[str, float] = {
    "shoulder_pan": 36.0,
    "shoulder_lift": 36.0,
    "elbow_flex": 36.0,
    "wrist_flex": 14.0,
    "wrist_yaw": 14.0,
    "wrist_roll": 14.0,
    "gripper": 14.0,
}

FIRMWARE_LIMIT_CUR_A: dict[str, float] = {
    "shoulder_pan": 57.0,
    "shoulder_lift": 57.0,
    "elbow_flex": 57.0,
    "wrist_flex": 16.0,
    "wrist_yaw": 16.0,
    "wrist_roll": 16.0,
    "gripper": 16.0,
}

DEFAULT_MIT_KP: dict[str, float] = {
    "shoulder_pan": 60.0,
    "shoulder_lift": 120.0,
    "elbow_flex": 120.0,
    "wrist_flex": 60.0,
    "wrist_yaw": 40.0,
    "wrist_roll": 40.0,
}

DEFAULT_MIT_KD: dict[str, float] = {
    "shoulder_pan": 3.0,
    "shoulder_lift": 10.0,
    "elbow_flex": 10.0,
    "wrist_flex": 5.0,
    "wrist_yaw": 4.0,
    "wrist_roll": 4.0,
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ThermalConfig(_StrictModel):
    """Debounced motor thermal policy with 10 C active-home margin below native cutoff."""

    startup_max_c: float = Field(default=115.0, gt=0.0, le=125.0)
    auto_home_c: float = Field(default=115.0, gt=0.0, le=125.0)
    hard_disable_c: float = Field(default=125.0, gt=0.0, le=135.0)
    debounce_frames: int = Field(default=5, ge=1, le=60)
    max_plausible_c: float = Field(default=150.0, gt=100.0, le=300.0)

    @model_validator(mode="after")
    def _validate_order(self) -> ThermalConfig:
        if not (0.0 < self.startup_max_c <= self.auto_home_c <= self.hard_disable_c - 10.0):
            raise ValueError(
                "Thermal thresholds require 0 < startup_max_c <= auto_home_c <= hard_disable_c - 10"
            )
        return self


class TrackingConfig(_StrictModel):
    """Feedback-aware reference advancement bounds."""

    soft_error_deg: float = Field(default=25.0, gt=0.0)
    hard_error_deg: float = Field(default=40.0, gt=0.0)
    max_wait_s: float = Field(default=10.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> TrackingConfig:
        if self.soft_error_deg >= self.hard_error_deg:
            raise ValueError("soft_error_deg must be strictly less than hard_error_deg")
        return self


class MotionConfig(_StrictModel):
    """Rate limits, IK tolerances, and episode budgets."""

    hz: int = Field(default=30, gt=0)
    arm_speed_deg_s: float = Field(default=45.0, gt=0.0)
    gripper_speed_deg_s: float = Field(default=60.0, gt=0.0)
    ik_pos_tol_m: float = Field(default=0.002, gt=0.0)
    ik_rot_tol_rad: float = Field(default=0.02, gt=0.0)
    max_segment_joint_jump_rad: float = Field(default=0.45, gt=0.0)
    max_steps: int = Field(default=3600, gt=0)
    max_enabled_duration_s: float = Field(default=900.0, gt=0.0)
    control_gap_timeout_s: float = Field(default=0.5, gt=0.0)
    feedback_stale_s: float = Field(default=0.12, gt=0.0)
    gravity_sag_compensation: bool = True
    gravity_sag_max_deg: float = Field(default=4.0, ge=0.0, le=6.0)
    normalized_opening_tolerance: float = Field(default=0.03, gt=0.0, le=0.5)


class TcpConfig(_StrictModel):
    """Optional flange-to-grasp-site transform in the nominal gripper_end frame."""

    offset_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_radius_m: float = Field(default=0.12, ge=0.0)


class ShutdownConfig(_StrictModel):
    """Safe homing and release-before-home behavior for grasped objects."""

    release_gripper_before_home: bool = True
    release_opening: float = Field(default=0.85, ge=0.0, le=1.0)
    gripper_clamped_threshold_deg: float = Field(default=180.0, ge=0.0, le=GRIPPER_MAX_DEG)
    home_timeout_s: float = Field(default=65.0, gt=0.0)
    front_home_limit_m: float = Field(default=0.50, gt=0.0)
    front_home_clearance_m: float = Field(default=0.03, gt=0.0)
    startup_arm_zero_tol_deg: float = Field(default=2.0, gt=0.0)
    startup_gripper_zero_tol_deg: float = Field(default=1.5, gt=0.0)
    homing_arm_tol_deg: float = Field(default=5.0, gt=0.0)
    homing_gripper_tol_deg: float = Field(default=3.0, gt=0.0)
    disable_retries: int = Field(default=3, ge=1, le=10)
    homing_client_dir: str | None = None


class CameraSpec(_StrictModel):
    """One USB camera stream profile."""

    device: str = Field(min_length=1)
    width: int = Field(default=640, gt=0)
    height: int = Field(default=480, gt=0)
    fps: int = Field(default=30, gt=0)
    fourcc: str = Field(default="MJPG", min_length=4, max_length=4)
    role: Literal["scene", "wrist"] | None = None


class CamerasConfig(_StrictModel):
    """Scene and wrist camera bindings; calibration stays optional for Pure-RGB."""

    front: CameraSpec
    side: CameraSpec
    extra: dict[str, CameraSpec] = Field(default_factory=dict)
    capture_mode: Literal["persistent", "sequential"] = "persistent"
    sequential_warmup_frames: int = Field(default=3, ge=1, le=10)
    has_calibration: bool = False

    @model_validator(mode="after")
    def _validate_cameras(self) -> CamerasConfig:
        for name in self.extra:
            if not name or not name.strip():
                raise ValueError("Extra camera name must be non-empty")
            if name in ("front", "side"):
                raise ValueError(f"Extra camera name {name!r} collides with reserved camera")
        return self

    def specs(self) -> dict[str, CameraSpec]:
        """Return configured cameras in deterministic order (scene views first, wrist last)."""
        return {"front": self.front, **self.extra, "side": self.side}

    def role_for(self, name: str) -> Literal["scene", "wrist"]:
        """Resolve the camera role for a configured camera name."""
        spec = self.specs()[name]
        if spec.role is not None:
            return spec.role
        return "wrist" if name == "side" else "scene"


class StationConfig(_StrictModel):
    """Complete B601-RS station descriptor loaded from an installation config JSON."""

    robot_id: str = Field(default="follower1", min_length=1)
    can_channel: str = Field(default="can0", min_length=1)
    can_bitrate: int = Field(default=1_000_000, gt=0)
    usb_path: str | None = None
    motor_identities: dict[str, str]
    calibration_dir: str = Field(min_length=1)
    calibration_sha256: str | None = None
    lock_paths: tuple[str, ...] = ()
    task: str = "Unscrew the light bulb"
    task_id: str = "screw-bulb"
    policy_frame_mode: Literal["hardware_native_zero"] = "hardware_native_zero"
    cameras: CamerasConfig
    thermal: ThermalConfig = Field(default_factory=ThermalConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    tcp: TcpConfig = Field(default_factory=TcpConfig)
    shutdown: ShutdownConfig = Field(default_factory=ShutdownConfig)
    limits_deg: tuple[tuple[float, float], ...] = PHYSICAL_LIMITS_DEG

    @model_validator(mode="after")
    def _validate_station(self) -> StationConfig:
        if set(self.motor_identities) != set(MOTOR_IDS):
            raise ValueError("motor_identities must declare exact keys '1' through '7'")
        if len(self.limits_deg) != 7:
            raise ValueError("limits_deg must contain 7 (low, high) pairs")
        for idx, (lo, hi) in enumerate(self.limits_deg):
            if lo > 0.0 or hi < 0.0 or lo >= hi:
                raise ValueError(f"Joint {JOINTS[idx]} zero must lie strictly inside limits {(lo, hi)}")
        return self


def load_station_config(path: str | Path) -> StationConfig:
    """Load and validate a StationConfig JSON file, resolving relative calibration paths."""
    resolved = Path(path).expanduser().resolve()
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    cal_dir = Path(raw["calibration_dir"]).expanduser()
    if not cal_dir.is_absolute():
        raw["calibration_dir"] = str((resolved.parent / cal_dir).resolve())
    return StationConfig.model_validate(raw)
