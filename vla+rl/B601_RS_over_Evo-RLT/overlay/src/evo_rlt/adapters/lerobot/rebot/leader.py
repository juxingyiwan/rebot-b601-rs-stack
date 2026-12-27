"""Native follower MIT/gravity sender with a guarded leader mode transition.

Encoder history is used only for motion trips, never to calculate motor torque.
The installed native sender and motor-internal Kd provide all damping.
"""
from collections import deque
import time
import numpy as np
from .joints import JOINTS
from .manual import EXPECTED_KP, EXPECTED_KD
from .dual_control import B601ArmRuntime, ManualProfile, physical_to_action, vector
from .lifecycle import CommandRejected


class LeaderRuntime(B601ArmRuntime):
    def __init__(self, robot, role, *, trial, gravity, sender_factory=None):
        if role != 'leader' or gravity is None:
            raise CommandRejected('Native manual mode requires the registered leader and gravity model')
        profile = ManualProfile.from_dict(trial)
        super().__init__(robot, role, manual_profile=profile, gravity=gravity)
        self.trial = trial
        self.kp = np.array([robot.config.mit_kp[j] for j in JOINTS[:6]])
        self.kd = np.array([robot.config.mit_kd[j] for j in JOINTS[:6]])
        native_kd = tuple(robot.config.gravity_mit_kd[j] for j in JOINTS[:6])
        if tuple(self.kp) != EXPECTED_KP or tuple(self.kd) != EXPECTED_KD:
            raise CommandRejected('Native position gains changed')
        if (('manual_kp' not in trial and native_kd != profile.damping[:6])
                or profile.damping[6] != 1.5):
            raise CommandRejected('Manual damping must use the installed native driver Kd')
        if robot.config.gravity_compensation:
            raise CommandRejected('The real position/homing configuration must keep gravity disabled')
        if sender_factory is None:
            from .native_manual import NativeManualSender
            sender_factory = NativeManualSender
        self.sender = sender_factory(robot)
        self.encoder_samples = deque()
        self.encoder_velocity = self.velocity_window_s = None
        self.transition_started = self.entry_target = None
        self.release_started = self.release_anchor = self.release_target = None
        self.release_parameters = None
        self.last_manual_feedforward = None
        self.last_manual_parameters = None
        self.candidate_alpha = None
        self.ready_announced = False
        from .manual_pose_hold import ManualPoseHold
        self.pose_hold = ManualPoseHold(profile.pose_hold)
        self.last_manual_target = None
        self.last_pose_state = None
        self.last_hold_pd_nm = None
        self.hold_release_allowed = False

    def blend(self):
        if self.transition_started is None:
            return 0.
        x = np.clip((time.monotonic()-self.transition_started)/self.profile.transition_seconds, 0., 1.)
        return float(x*x*(3.-2.*x))

    def release_blend(self):
        if self.release_started is None:
            return 1.
        x = np.clip((time.monotonic()-self.release_started)/self.profile.transition_seconds, 0., 1.)
        return float(x*x*(3.-2.*x))

    def runtime_mode(self):
        if self.release_started is not None:
            return 'follower_position_transition_out'
        if self.mode=='manual':
            return 'leader_manual' if self.ready_announced else 'leader_manual_transition_in'
        return 'follower_position'

    def snapshot(self):
        result = super().snapshot()
        now, q = result['sampled_monotonic'], vector(result['physical'])
        if self.encoder_samples and now <= self.encoder_samples[-1][0]:
            raise CommandRejected('Non-monotonic motion diagnostic timestamp')
        self.encoder_samples.append((now, q.copy()))
        while len(self.encoder_samples)>1 and now-self.encoder_samples[0][0]>.15:
            self.encoder_samples.popleft()
        dt = now-self.encoder_samples[0][0]
        self.velocity_window_s = dt
        self.encoder_velocity = np.deg2rad(q-self.encoder_samples[0][1])/dt if dt>=.05 else None
        result.update(manual_ready=self.mode=='manual' and self.ready_announced,
            position_ready=self.mode=='position' and self.release_started is None,
            runtime_mode=self.runtime_mode(),
            manual_transition_fraction=self.blend(),
            position_transition_fraction=self.release_blend(),
            diagnostic_encoder_velocity_rad_s=None if self.encoder_velocity is None else self.encoder_velocity.tolist(),
            diagnostic_encoder_velocity_window_s=dt,
            last_manual_feedforward_nm=self.last_manual_feedforward,
            manual_target_source=('captured_on_entry' if self.pose_hold.capture_reason=='entry' else 'captured_after_quiet') if self.pose_hold.state=='HOLD' else 'fresh_measured_pose',
            manual_pose_state=self.pose_hold.state,last_manual_target_deg=self.last_manual_target,
            manual_hold_gains='native_position' if self.pose_hold.state=='HOLD' else 'manual_compliant',
            manual_hold_release_armed=self.pose_hold.release_armed,
            manual_hold_release_allowed=self.hold_release_allowed,
            manual_hold_pd_nm=self.last_hold_pd_nm,
            gravity_feedforward_fades=True,
            damping_backend='native_motor_mit_kd', software_total_torque_cap=False)
        return result

    def _manual_commands(self, measured):
        measured = self._validate_measured(measured)
        if self.encoder_velocity is None:
            raise CommandRejected('Manual motion guard requires 50 ms of encoder history')
        gravity = np.asarray(self.gravity(measured), dtype=float)
        if gravity.shape != (6,):
            raise CommandRejected('Expected six fresh model torques')
        gravity = gravity*np.asarray(self.profile.gravity_scale)
        caps = np.asarray(self.profile.feedforward_caps)
        if gravity.shape!=(6,) or not np.isfinite(gravity).all() or np.any(np.abs(gravity)>caps[:6]-.5):
            raise CommandRejected('Gravity prediction invalid or leaves less than 0.5 Nm feedforward margin')
        velocity_deg_s = np.rad2deg(self.encoder_velocity)
        exceeded = np.flatnonzero(np.abs(velocity_deg_s)>np.array([90.]*6+[270.]))
        if len(exceeded):
            self.robot.sft_home.emit('supported_manual_speed_rejected',
                joints=[dict(joint=JOINTS[i],velocity_deg_s=float(velocity_deg_s[i]),limit_deg_s=90. if i<6 else 270.) for i in exceeded],
                measured_physical_deg=measured.tolist(), encoder_velocity_deg_s=velocity_deg_s.tolist(),
                encoder_velocity_window_s=self.velocity_window_s,manual_ready=self.ready_announced)
            raise CommandRejected('Supported trial gross joint-speed bound exceeded')
        alpha = self.blend()
        anchor = measured if self.entry_target is None else self.entry_target
        if not self.ready_announced:
            if np.any(np.abs(measured-anchor)>[5.]*6+[15.]):
                raise CommandRejected('Motion during manual transition exceeded bound')
            if alpha>=1. and np.any(np.abs(velocity_deg_s)>[5.]*6+[20.]):
                raise CommandRejected('Arm not settled at the end of manual transition')
        # HOLD needs actual load-bearing position stiffness. FOLLOW retains
        # the existing compliant gains and fresh measured targets. A speed
        # event alone cannot authorize dropping a substantial holding effort.
        # This is a PD-step guard, not a hand-contact or gravity verifier.
        pd=np.zeros(6) if self.pose_hold.target is None else self.kp*np.deg2rad(self.pose_hold.target-measured[:6])
        self.last_hold_pd_nm=pd.tolist()
        self.hold_release_allowed=bool(np.all(np.abs(pd)<=np.array([1.,1.,1.,.3,.3,.3])))
        manual_target=self.pose_hold.command(measured,velocity_deg_s,self.encoder_samples[-1][0],
            active=bool(alpha>=1.),allow_release=self.hold_release_allowed)
        held=self.pose_hold.state=='HOLD'
        parameters=dict(
            kp=self.kp if held else (1-alpha)*self.kp+alpha*np.array(self.profile.kp),
            kd=self.kd if held else (1-alpha)*self.kd+alpha*np.array(self.profile.damping[:6]),
            gravity=alpha*gravity,
            gripper_kp=(1-alpha)*self.robot.config.gripper_mit_kp,
            gripper_kd=(1-alpha)*self.robot.config.gripper_mit_kd,
            gripper_feedforward_limit=(1-alpha)*self.robot.config.gripper_mit_torque_limit+alpha*caps[6])
        self.sender.prepare(manual_target,**parameters)
        self.candidate_manual_target = manual_target.tolist()
        self.candidate_alpha = alpha
        self.candidate_feedforward = self.sender.feedforward
        self.candidate_parameters = {k:(float(v) if np.asarray(v).ndim==0 else np.asarray(v,dtype=float).copy())
                                     for k,v in parameters.items()}

    def _send_manual(self, measured):
        if self.mode!='manual' and self.transition_started is None:
            self.entry_target = vector(measured).copy()
            self.transition_started = time.monotonic()
            self.ready_announced = False
            self.pose_hold.begin(measured)
        self._manual_commands(measured)
        self.sender.send()
        self.last_manual_target = self.candidate_manual_target
        if self.pose_hold.state!=self.last_pose_state:
            self.robot.sft_home.emit('manual_pose_hold_state',state=self.pose_hold.state,
                target_physical_deg=self.last_manual_target,measured_physical_deg=vector(measured).tolist(),
                capture_reason=self.pose_hold.capture_reason,
                hand_contact_detected=False)
            self.last_pose_state=self.pose_hold.state

    def _send(self, target, mode):
        if mode=='manual':
            if self.release_started is not None:
                raise CommandRejected('Cannot re-enter manual mode during position transition')
            super()._send(target,mode)
            self.last_manual_feedforward = self.candidate_feedforward
            self.last_manual_parameters = self.candidate_parameters
            if (self.candidate_alpha==1. and not self.ready_announced
                    and (not self.profile.pose_hold.enabled or self.pose_hold.release_armed)):
                self.robot.sft_home.emit('supported_manual_ready',transition_seconds=self.profile.transition_seconds,damping_backend='native_motor_mit_kd')
                self.ready_announced = True
        else:
            self._send_position(target)

    def _send_position(self,target):
        if self.mode!='manual' and self.release_started is None:
            super()._send(target,'position')
            return
        measured=self._validate_measured(self.snapshot()['physical'])
        target=self._validate_target(target)
        self._validate_tracking(target,measured)
        if self.release_started is None:
            if self.last_manual_parameters is None:
                raise CommandRejected('Missing applied manual parameters for position transition')
            self.release_started=time.monotonic()
            self.release_anchor=measured.copy()
            self.release_target=target.copy()
            self.release_parameters=self.last_manual_parameters
            self.ready_announced=False
            self.robot.sft_home.emit('supported_position_transition_started',
                transition_seconds=self.profile.transition_seconds,
                from_physical_deg=self.release_anchor.tolist(),to_physical_deg=target.tolist())
        elif not np.array_equal(target,self.release_target):
            raise CommandRejected('Position target changed during controller transition')
        beta=self.release_blend();p=self.release_parameters
        command=(1.-beta)*self.release_anchor+beta*self.release_target
        self.sender.prepare(command,
            kp=(1.-beta)*p['kp']+beta*self.kp,
            kd=(1.-beta)*p['kd']+beta*self.kd,
            gravity=(1.-beta)*p['gravity'],
            gripper_kp=(1.-beta)*p['gripper_kp']+beta*self.robot.config.gripper_mit_kp,
            gripper_kd=(1.-beta)*p['gripper_kd']+beta*self.robot.config.gripper_mit_kd,
            gripper_feedforward_limit=(1.-beta)*p['gripper_feedforward_limit']+beta*self.robot.config.gripper_mit_torque_limit)
        release_feedforward=self.sender.feedforward
        self.sender.send()
        self.last_manual_feedforward=release_feedforward
        if beta>=1.:
            # The final MIT frame already has the native position gains, zero
            # gravity FF and the same target.  The first native position frame
            # is therefore continuous in target and controller parameters.
            self.robot.send_action(physical_to_action(target))
            self.sender.reset();self.pose_hold.reset()
            self.last_manual_target=self.last_pose_state=None
            self.transition_started=self.entry_target=None
            self.release_started=self.release_anchor=self.release_target=None
            self.release_parameters=self.last_manual_parameters=None
            self.ready_announced=False
            self.robot.sft_home.emit('supported_position_ready',physical_deg=target.tolist())

    def after_reset(self):
        super().after_reset()
        self.sender.reset()
        self.pose_hold.reset();self.last_manual_target=self.last_pose_state=None
        self.encoder_samples.clear()
        self.encoder_velocity = self.velocity_window_s = None
        self.transition_started = self.entry_target = None
        self.release_started = self.release_anchor = self.release_target = None
        self.release_parameters = self.last_manual_parameters = None
        self.ready_announced = False
        self.last_hold_pd_nm=None;self.hold_release_allowed=False
