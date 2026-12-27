"""Rebot embodiment adapter for LeRobot's standard device factories."""
from .config import RebotFollowerConfig, RebotLeaderConfig
from .devices import RebotFollower, RebotLeader

__all__ = ['RebotFollowerConfig', 'RebotLeaderConfig', 'RebotFollower', 'RebotLeader']
