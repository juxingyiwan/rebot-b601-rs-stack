"""LeRobot device contracts backed by the same guarded CAN owner driver."""
from dataclasses import replace
from pathlib import Path
from lerobot.robots import Robot
from lerobot.teleoperators import Teleoperator
from .config import RebotFollowerConfig, RebotLeaderConfig
from .dual_control import KEYS


def _registered_config(config, role):
    from .registered_arm import registration
    arm = registration(role)
    if config.id not in (None, arm['robot_id']):
        raise ValueError('Device id differs from the registered '+role)
    if config.calibration_dir is not None and Path(config.calibration_dir).resolve() != arm['calibration'].parent:
        raise ValueError('Device calibration differs from the registered '+role)
    return replace(config, id=arm['robot_id'], calibration_dir=arm['calibration'].parent)


class _Device:
    _session = None

    @property
    def session(self):
        if self._session is None:
            from .session import RebotSession
            robot_config = self.config if isinstance(self.config, RebotFollowerConfig) else RebotFollowerConfig()
            teleop_config = self.config if isinstance(self.config, RebotLeaderConfig) else RebotLeaderConfig()
            self._session = RebotSession(robot_config, teleop_config, devices=False)
        return self._session

    @property
    def action_features(self):
        return dict.fromkeys(KEYS, float)

    @property
    def is_connected(self):
        return self._session is not None and self._session.controller.connected

    @property
    def is_calibrated(self):
        # Calibration hashes are rechecked by each owner before every enable.
        from .registered_arm import registration
        registration(self.role)
        return True

    def connect(self, calibrate=True):
        session = self.session
        if not session.controller.prepared:
            session.prepare()
        session.controller.connect()

    def disconnect(self):
        if self._session is not None:
            self._session.close()

    def calibrate(self):
        raise RuntimeError('Encoder-zero writes require a separate, explicit calibration procedure')

    def configure(self):
        pass


class RebotFollower(_Device, Robot):
    config_class = RebotFollowerConfig
    # Preserve the trained policy/dataset robot type; the factory config choice
    # is independently named rebot_follower.
    name = 'seeed_b601_rs_follower'
    role = 'follower'

    def __init__(self, config):
        config = _registered_config(config, self.role)
        super().__init__(config)
        self.config = config

    @property
    def observation_features(self):
        return {**self.action_features,
            **{k: (c.height, c.width, 3) for k, c in self.config.cameras.items()}}

    @property
    def cameras(self):
        return self.session.controller.cameras

    def get_observation(self):
        return self.session.controller.observation()

    def send_action(self, action):
        return self.session.controller.send(action)

    def reset(self):
        self.session.controller.park()


class RebotLeader(_Device, Teleoperator):
    config_class = RebotLeaderConfig
    name = 'rebot_leader'
    role = 'leader'

    def __init__(self, config):
        config = _registered_config(config, self.role)
        super().__init__(config)
        self.config = config

    @property
    def feedback_features(self):
        return self.action_features

    def get_action(self):
        return self.session.controller.action()

    def send_feedback(self, feedback):
        return self.session.controller.feedback(feedback)

    def set_manual_control(self, enabled):
        self.session.controller.set_manual(enabled)
