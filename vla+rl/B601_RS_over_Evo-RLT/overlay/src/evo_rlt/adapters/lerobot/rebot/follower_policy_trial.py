"""Explicit single-follower Pi05 task scope using the existing native recorder."""
from functools import partial
import json
from pathlib import Path
import time
import numpy as np

from .access import PROJECT_ROOT,require_hardware_available
from .controller import PairController
from .dual_control import B601ArmRuntime,physical_to_action,action_to_physical,vector,POSITION_TRACKING_LIMIT_DEG
from .dual_session import ArmOwner,DualArmSession
from .lifecycle import CommandRejected
from .joints import JOINTS
from .policy_frame import load_policy_frame
from .position_probe import PositionProbeScope
from .record_trial import TrialControl,confirm_enter
from .registered_arm import registration
from .session import RebotSession
from .thermal_policy import START_UPPER_EXCLUSIVE_C


class FollowerOwnerSession(DualArmSession):
    required_roles=frozenset(('follower',))


def task_tracking(target,measured,bounds):
    """Compute per-joint tracking difference for telemetry."""
    from .driver_limits import normalize_measured_boundary
    bounds=np.asarray(bounds,dtype=float)
    q=normalize_measured_boundary(vector(measured),bounds);target=vector(target)
    return (target-q).tolist()


class FollowerPolicyRuntime(B601ArmRuntime):
    def _validate_tracking(self,target,measured):
        task_tracking(target,measured,self.limits)


class FollowerPolicyScope(PositionProbeScope):
    def __init__(self,robot,role):
        if role!='follower':raise CommandRejected('Only the registered follower may run a policy trial')
        super().__init__(robot,role)
        self.deadline=None;self.last_target=None;self.last_changed=None
        if tuple(robot.motor_names)!=JOINTS:raise CommandRejected('Unexpected native follower motor order')
        self.bounds=np.asarray([robot.config.joint_limits[j] for j in JOINTS],dtype=float)

    def check_startup_pose(self,measured):
        from .driver_limits import normalize_measured_boundary
        q=normalize_measured_boundary(vector(measured),self.bounds)
        return np.clip(q,self.bounds[:,0],self.bounds[:,1])

    def bind(self):
        if self.last_target is not None:raise CommandRejected('Policy scope cannot be restarted')
        self.deadline=None
        self.last_target=np.zeros(7);self.last_changed=time.monotonic()

    def validate_target(self,q):
        q=vector(q)
        if self.last_target is None:raise CommandRejected('Policy trial runtime is not bound')
        if np.any(q<self.bounds[:,0]) or np.any(q>self.bounds[:,1]):
            raise CommandRejected('Policy trial target outside registered motor limits')
        self.last_target=q.copy();self.last_changed=time.monotonic()


def owner_factory(spec,emit,stop):
    if spec.role!='follower':raise CommandRejected('Leader is forbidden in single-follower policy trials')
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .lifecycle import make_follower
    arm=registration('follower')
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],can_adapter='socketcan',
        calibration_dir=arm['calibration'].parent,cameras={})
    return make_follower(cfg,emit,registered_role='follower',lock_owned=True,stop_event=stop,
        operation='policy_trial',startup_reason='policy_trial',startup_temperature_limit_c=START_UPPER_EXCLUSIVE_C)


def runtime_factory(robot,spec):
    if spec.role!='follower':raise CommandRejected('Policy runtime can only own the follower')
    robot._policy_trial.bind()
    return FollowerPolicyRuntime(robot,'follower')


class FollowerPolicyControl(TrialControl):
    def _position_tracking(self,rows):
        return {r:task_tracking(s['commanded_physical'],s['physical'],s['limits']) for r,s in rows.items()}
    def _automatic_thermal_return(self,reason):
        self.emit('automatic_thermal_return_requested',reason=str(reason),active_roles=['follower'])
        print('[温度自动回零] 从臂达到65°C，停止策略，自动回零禁用；请停止触碰。',flush=True)
        self.session.request_stop()

    def send_role_action(self,role,action):
        if role!='follower':raise CommandRejected('Single-follower policy cannot send a leader command')
        return self.send_policy_action(action)

    def send_policy_action(self,action):
        def send():
            rows=self._snapshots()
            if set(rows)!={'follower'}:raise CommandRejected('Unexpected owner in follower-only trial')
            s=rows['follower'];tracking=self._position_tracking(rows)
            if self.last_target is None:
                self.limits=np.asarray(s['limits'],dtype=float)
                if self.limits.shape!=(7,2) or not np.isfinite(self.limits).all() or np.any(self.limits[:,0]>=self.limits[:,1]):
                    raise CommandRejected('Invalid follower motor limits')
                self.last_target=vector(s['commanded_physical']);self.last_update=time.monotonic()
            requested=action_to_physical(action)
            bounded=np.clip(requested,self.limits[:,0],self.limits[:,1]);target=self._limited_target(bounded)
            self.emit('policy_target',requested_physical_deg=requested.tolist(),bounded_physical_deg=bounded.tolist(),
                limited_physical_deg=target.tolist(),measured_physical_deg=s['physical'],tracking_error_deg=tracking,
                active_roles=['follower'])
            self.epoch+=1
            p=dict(epoch=self.epoch,physical=target.tolist(),mode='position')
            ready=self.session.runtime_exchange('prepare',{'follower':p})
            if ready['follower'].get('prepared')!=self.epoch:raise CommandRejected('Missing follower prepare acknowledgement')
            applied=self.session.runtime_exchange('commit',{'follower':dict(epoch=self.epoch)})
            if applied['follower'].get('committed')!=self.epoch:raise CommandRejected('Missing follower commit acknowledgement')
            self.last_target=target.copy();self.last_update=time.monotonic()
            result=physical_to_action(target)
            self.emit('policy_applied',epoch=self.epoch,action=result,active_roles=['follower'])
            return result
        return self._guarded(send)

    def set_manual_control(self,enabled):
        raise CommandRejected('Single-follower Pi05 trial has no manual mode')


class FollowerPolicyController(PairController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.control_factory=partial(FollowerPolicyControl,max_speed_deg_s=None,on_fault=self.capture_for_home)
        self.return_authorized=False;self.capture_in_progress=False

    def prepare(self):
        if self.prepared or self.closed:raise RuntimeError('Policy preparation may run only once')
        self.output_dir.mkdir(parents=True,exist_ok=True)
        (self.output_dir/'coordinates.json').write_text(json.dumps(self.policy_frame.summary(),indent=2))
        for camera in self.cameras.values():camera.connect()
        self.prepared=True  # No owner or motor is opened before final onsite confirmation.
        self._status('warming_policy')

    def _status(self,phase):
        (self.output_dir/'status.json').write_text(json.dumps(dict(phase=phase,time=time.time(),active_roles=['follower'])))

    def connect(self):
        if self.connected:return
        self.return_authorized=False
        self._status('ready_to_start')
        super().connect();self._status('policy_running')

    def send(self,action):
        return self.policy_frame.from_hardware_action(self.control.send_policy_action(self.policy_frame.to_hardware_action(action)))

    def _preview(self):
        import cv2
        for name,camera in self.cameras.items():
            frame=camera.async_read()
            cv2.imwrite(str(self.output_dir/(name+'_final.jpg')),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))

    def capture_for_home(self,reason='policy trial finished'):
        if self.return_authorized or self.capture_in_progress or not self.connected or self.control is None:return
        self.capture_in_progress=True
        try:
            self._command_event('trial_capture_requested',reason=str(reason))
            self.session.runtime_exchange('capture_hold',{'follower':dict(reason=reason)})
            try:self._preview()
            except Exception as exc:self._command_event('preview_failed',error=str(exc))
            self._status('holding_for_home')
            self.return_authorized=True;self._command_event('trial_operator_home_confirmed',reason=str(reason))
        finally:self.capture_in_progress=False

    def park(self):
        self.capture_for_home()
        super().park()


class FollowerPolicyRecording(RebotSession):
    def __init__(self,robot_config,teleop_config,*,output_dir,episode_seconds=60.,devices=True):
        from .config import RebotFollowerConfig
        if not isinstance(robot_config,RebotFollowerConfig) or teleop_config is not None:
            raise ValueError('Follower policy trial requires only a follower and no teleoperator')
        if type(episode_seconds) not in (int,float) or not np.isfinite(episode_seconds) or episode_seconds<=0:
            raise ValueError('Single-follower trial requires positive finite seconds')
        from lerobot.cameras.utils import make_cameras_from_configs
        cameras=make_cameras_from_configs(robot_config.cameras)
        owner=ArmOwner('follower',registration('follower')['interface'],owner_factory,
            runtime_factory=runtime_factory,factory_receives_stop=True)
        directory=Path(output_dir)
        self.controller=FollowerPolicyController([owner],cameras,directory,
            session_factory=FollowerOwnerSession,policy_frame=load_policy_frame())
        self.policy_dispatcher=None;self.diagnostics_dir=directory
        if devices:
            from lerobot.robots.utils import make_robot_from_config
            from evo_rlt.adapters.lerobot.embodiment import RecordingSession
            robot=make_robot_from_config(robot_config);robot._session=self
            RecordingSession.__init__(self,robot,None)

    def prepare(self):
        require_hardware_available('policy_trial');self.controller.prepare()

    def data_context(self):
        arm=registration('follower')
        return dict(schema='evo-rlt.follower-policy-trial.v1',active_roles=['follower'],leader_enabled=False,
            coordinates=self.controller.policy_frame.summary(),motor_identities=arm['motor_identities'],
            calibration_sha256=arm['calibration_sha256'],training_eligible=True)


def make_session(robot_config,teleop_config,**options):
    return FollowerPolicyRecording(robot_config,teleop_config,**options)
