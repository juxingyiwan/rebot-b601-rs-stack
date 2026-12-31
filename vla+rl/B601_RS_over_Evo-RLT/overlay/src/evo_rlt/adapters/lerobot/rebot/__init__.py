"""Rebot embodiment adapter for LeRobot's standard device factories."""

__all__ = ['RebotFollowerConfig', 'RebotLeaderConfig', 'RebotFollower', 'RebotLeader']


def __getattr__(name):
    if name in ('RebotFollowerConfig', 'RebotLeaderConfig'):
        from . import config
        return getattr(config, name)
    if name in ('RebotFollower', 'RebotLeader'):
        from . import devices
        return getattr(devices, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
