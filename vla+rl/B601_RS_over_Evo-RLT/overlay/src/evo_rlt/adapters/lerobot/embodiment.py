"""Optional hardware lifecycle capabilities for the stock recording pipeline.

The framework owns policy/HIL/replay semantics. An embodiment owns only device
construction, safe lifecycle, action dispatch and its data-coordinate context.
"""
from dataclasses import dataclass, field
from importlib import import_module
import json
from pathlib import Path


@dataclass
class RecordingSessionConfig:
    factory: str
    options: dict = field(default_factory=dict)


class RecordingSession:
    warmup_while_parked = False
    parked_between_episodes = False
    policy_dispatcher = None
    diagnostics_dir = None

    def __init__(self, robot, teleop):
        self.robot, self.teleop = robot, teleop

    def prepare(self):
        pass

    def enter_episode(self):
        if not self.robot.is_connected:
            self.robot.connect()
        if self.teleop is not None and not self.teleop.is_connected:
            self.teleop.connect()

    def exit_episode(self):
        pass

    def data_context(self):
        return None

    def emit(self, kind, **fields):
        pass

    def quiesce(self):
        """Optional guarded stop before framework workers/finalizers are joined.

        Stock devices retain the framework's existing disconnect order.
        Embodiments with owner processes may stop them here and close idempotently.
        """
        pass

    def close(self):
        try:
            if self.robot.is_connected:
                self.robot.disconnect()
        finally:
            if self.teleop is not None and self.teleop.is_connected:
                self.teleop.disconnect()


def make_recording_session(config, robot_config, teleop_config):
    if config is not None:
        module, separator, name = config.factory.partition(":")
        if not separator or not module or not name:
            raise ValueError("Session factory must be a module:function")
        session = getattr(import_module(module), name)(robot_config, teleop_config, **config.options)
        if not isinstance(session, RecordingSession):
            raise TypeError("Session factory must return a RecordingSession")
        return session
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    return RecordingSession(make_robot_from_config(robot_config),
        make_teleoperator_from_config(teleop_config) if teleop_config is not None else None)


def persist_data_context(dataset_root, context, *, resume):
    if context is None:
        return
    path = Path(dataset_root)/'meta/embodiment_context.json'
    if resume and (not path.is_file() or json.loads(path.read_text()) != context):
        raise ValueError('Cannot resume with a different or unknown embodiment context')
    pending = path.with_suffix('.json.tmp')
    pending.write_text(json.dumps(context, indent=2)+'\n')
    pending.replace(path)
