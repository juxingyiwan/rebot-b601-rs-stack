"""Rebot embodiment composition. No dependency on recorder, policy or replay."""
from pathlib import Path
import time

from evo_rlt.adapters.lerobot.embodiment import RecordingSession
from .access import PROJECT_ROOT, require_hardware_available, runtime_runs_root
from .controller import PairController, live_owner, live_runtime, load_manual_profile
from .dual_session import ArmOwner
from .manual import load_trial
from .policy_frame import load_policy_frame
from .registered_arm import registration


def manual_parameters(mode, profile_path=None):
    if mode not in ('disabled', 'trial', 'commissioned'):
        raise ValueError('Unknown manual mode')
    if mode == 'disabled':
        if profile_path is not None:
            raise ValueError('A disabled manual session cannot consume a profile')
        return None
    # V3 uses the same kernel as the accepted deflection probe. It must not
    # consult or inherit the suspended v2 velocity-follow trial parameters.
    data = None
    if mode=='commissioned' and profile_path is not None:
        from .guidance import SCHEMA
        import json
        source=Path(profile_path)
        if not source.is_absolute():source=PROJECT_ROOT/source
        if json.loads(source.read_text()).get('schema')==SCHEMA:
            data=load_manual_profile(source)
    if data is not None:
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
        from .manual import verify_model
        arm=registration('leader')
        verify_model(SeeedB601RSFollowerConfig(port=arm['interface'],cameras={}),data)
        return data
    data = load_trial()
    if data.get('execution_suspended', True):
        raise RuntimeError('Manual execution suspended: '+data.get('suspension_reason', 'commissioning required'))
    if mode == 'commissioned':
        profile = load_manual_profile(profile_path)
        if profile is None:
            raise ValueError('Commissioned manual mode requires an identity/zero-bound profile')
        from .dual_control import ManualProfile
        if profile != ManualProfile.from_dict(data):
            raise ValueError('Production and commissioning must use the identical manual controller parameters')
    # Validate before cameras, owners, prehome or model loading. The owner
    # validates again at runtime construction to catch changed references.
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .manual import verify_model
    arm = registration('leader')
    verify_model(SeeedB601RSFollowerConfig(port=arm['interface'], cameras={}), data)
    return data


class _PolicyDispatcher:
    def __init__(self, controller):
        self.controller = controller

    def send_action(self, action):
        return self.controller.send_policy(action)


class RebotSession(RecordingSession):
    warmup_while_parked = True
    parked_between_episodes = True

    def __init__(self, robot_config, teleop_config, *, manual_mode='disabled',
                 manual_profile=None, policy_sync_leader=True, apply_zero_offset=True,
                 output_dir=None, devices=True):
        from .config import RebotFollowerConfig, RebotLeaderConfig
        if not isinstance(robot_config, RebotFollowerConfig) or not isinstance(teleop_config, RebotLeaderConfig):
            raise TypeError('Rebot session requires native rebot_follower/rebot_leader configs')
        if type(apply_zero_offset) is not bool:
            raise ValueError('apply_zero_offset must be a boolean')
        parameters = manual_parameters(manual_mode, manual_profile)
        from lerobot.cameras.utils import make_cameras_from_configs
        cameras = make_cameras_from_configs(robot_config.cameras)
        owners = [ArmOwner(role, registration(role)['interface'], live_owner,
            options={'manual_parameters': parameters}, runtime_factory=live_runtime,
            factory_receives_stop=True) for role in ('follower', 'leader')]
        directory = runtime_runs_root()/'rebot'/str(time.time_ns()) if output_dir is None else Path(output_dir)
        policy_frame = load_policy_frame() if apply_zero_offset else load_policy_frame(apply_zero_offset=False)
        self.controller = PairController(owners, cameras, directory,
            manual_enabled=parameters is not None, policy_frame=policy_frame,
            policy_sync_leader=policy_sync_leader)
        self.policy_dispatcher = _PolicyDispatcher(self.controller)
        self.diagnostics_dir = directory
        if devices:
            from lerobot.robots.utils import make_robot_from_config
            from lerobot.teleoperators.utils import make_teleoperator_from_config
            robot = make_robot_from_config(robot_config)
            teleop = make_teleoperator_from_config(teleop_config)
            robot._session = teleop._session = self
            super().__init__(robot, teleop)

    def prepare(self):
        # Reject before cameras, owners or model initialization. Cleanup itself
        # is never gated by a new inhibit marker.
        require_hardware_available()
        self.controller.prepare()

    def enter_episode(self):
        self.controller.connect()

    def exit_episode(self):
        self.controller.park()

    def warmup_observation(self):
        return self.controller.warmup_observation()

    def data_context(self):
        return dict(schema='evo-rlt.rebot-context.v1',
            coordinates=self.controller.policy_frame.summary(),
            arms={r: dict(motor_identities=registration(r)['motor_identities'],
                          calibration_sha256=registration(r)['calibration_sha256'])
                  for r in ('follower', 'leader')})

    def emit(self, kind, **fields):
        self.controller._command_event(kind, **fields)

    def close(self):
        self.controller.close()

    def quiesce(self):
        self.close()


def make_session(robot_config, teleop_config, **options):
    return RebotSession(robot_config, teleop_config, **options)
