"""Registered LeRobot configs; constructing a device never opens hardware."""
from dataclasses import dataclass, field
from lerobot.cameras.configs import CameraConfig
from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig


@RobotConfig.register_subclass("rebot_follower")
@dataclass
class RebotFollowerConfig(RobotConfig):
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


@TeleoperatorConfig.register_subclass("rebot_leader")
@dataclass
class RebotLeaderConfig(TeleoperatorConfig):
    pass
