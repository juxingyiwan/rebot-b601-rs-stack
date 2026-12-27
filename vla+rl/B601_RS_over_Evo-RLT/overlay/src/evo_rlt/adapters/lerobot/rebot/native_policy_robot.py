"""Training-coordinate view of the current guarded native follower driver."""
from copy import deepcopy
import math,time
import numpy as np
from .dual_control import KEYS,action_to_physical,physical_to_action,vector
from .lifecycle import CommandRejected,make_follower
from .manual_control import thermal_pretrip
from .policy_frame import load_policy_frame
from .policy_position import task_tracking
from .thermal_policy import START_UPPER_EXCLUSIVE_C


class NativePolicyRobot:
    def __init__(self,robot,event,*,frame=None,camera_features=None):
        self.inner=robot;self.event=event
        self.frame=load_policy_frame() if frame is None else frame
        self.bounds=np.asarray([robot.config.joint_limits[k[:-4]] for k in KEYS],dtype=float)
        self.last_target=None;self.last_command_at=None
        self._camera_features={} if camera_features is None else dict(camera_features)

    def __getattr__(self,name):return getattr(self.inner,name)

    @property
    def observation_features(self):
        # The guarded motor config deliberately contains no cameras; native
        # _cameras_ft indexes that config, so the policy view owns its schema.
        return {**self.inner.action_features,**self._camera_features}

    def connect(self,calibrate=True):
        self.inner.connect()
        self.inner._policy_trial.bind()
        self.reset_command_anchor()

    def reset_command_anchor(self):
        # Call only after verified native home: its actual command was zero.
        self.last_target=np.zeros(7);self.last_command_at=time.monotonic()
        self.inner._policy_trial.last_target=self.last_target.copy()
        self.inner._policy_trial.last_changed=self.last_command_at

    def begin_segment(self,duration):
        if not math.isfinite(duration) or duration<=0:
            raise ValueError('Native B601 SFT segment requires duration > 0')
        life=self.inner.sft_home
        if not life.ready or life.closed or life.failure or life.policy_blocked:
            raise CommandRejected('Native SFT cannot start during home/stop/fault')
        self.inner._policy_trial.deadline=None

    def get_observation(self):
        measured,health=self.check_health()
        row=dict(zip(KEYS,self.frame.observation(measured).tolist()))
        row.update({name:camera.async_read() for name,camera in self.inner.cameras.items()})
        return row

    def check_health(self):
        measured,health=self.inner.sft_home.feedback().refresh_disabled()
        thermal_pretrip(float(health['temperature_max']),'native_sft')
        return measured,health

    def send_action(self,action):
        if self.last_target is None:raise CommandRejected('Native SFT is not connected and homed')
        measured,health=self.inner.sft_home.feedback().refresh_disabled()
        thermal_pretrip(float(health['temperature_max']),'native_sft')
        task_tracking(self.last_target,measured,self.bounds)
        requested=action_to_physical(self.frame.to_hardware_action(action))
        bounded=np.clip(requested,self.bounds[:,0],self.bounds[:,1])
        target=bounded.copy()
        errors=task_tracking(target,measured,self.bounds)
        result=self.inner.send_action(physical_to_action(target))
        observed=vector([result[k] for k in KEYS])
        if not np.allclose(observed,target,atol=1e-5,rtol=0):
            raise CommandRejected('Native driver changed the guarded SFT motor target')
        self.last_target=target.copy();self.last_command_at=time.monotonic()
        sent=self.frame.from_hardware_action(physical_to_action(target))
        self.event('native_sft_action',training_action=action,hardware_requested_deg=requested.tolist(),
            hardware_target_deg=target.tolist(),hardware_measured_deg=vector(measured).tolist(),
            tracking_error_deg=errors,health=health)
        return sent

    def disconnect(self):return self.inner.disconnect()


def make_policy_robot(config,event,*,lock_owned=True,startup_reason='startup'):
    from lerobot.cameras.utils import make_cameras_from_configs
    native=deepcopy(config);native.cameras={}
    robot=make_follower(native,event,lock_owned=lock_owned,registered_role='follower',
        startup_reason=startup_reason,operation='policy_trial',
        startup_temperature_limit_c=START_UPPER_EXCLUSIVE_C)
    robot.cameras=make_cameras_from_configs(config.cameras)
    features={name:(camera.height,camera.width,3) for name,camera in config.cameras.items()}
    return NativePolicyRobot(robot,event,camera_features=features)
