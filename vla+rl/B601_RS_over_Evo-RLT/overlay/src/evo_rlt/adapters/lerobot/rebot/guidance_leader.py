"""Formal owner adapter for the accepted six-axis supported guidance kernel.

Only qualified v3 profiles reach this adapter. Position mode uses the original
native driver. Hardware/identity/home ownership stays in the existing lifecycle.
"""
import copy
import logging
import time
import numpy as np

from .dual_control import B601ArmRuntime, physical_to_action, vector
from .guidance import SupportedGuidance, entry_frame, validate_parameters
from .deflection_guide import LIGHT_YIELD_NM
from .joints import JOINTS
from .lifecycle import CommandRejected,ThermalReturnRequired
from .manual_control import CaptureHold, EncoderVelocity, smooth, thermal_pretrip
from .position_probe import KP, KD


class DeflectionLeaderRuntime(B601ArmRuntime):
    def __init__(self,robot,role,*,trial,gravity,sender_factory=None):
        if role!='leader' or gravity is None:
            raise CommandRejected('Deflection guidance requires the leader gravity model')
        validate_parameters(trial)
        super().__init__(robot,role,gravity=gravity)
        self.trial=copy.deepcopy(trial)
        self.qualification=copy.deepcopy(trial['qualified_calibration'])
        self.scale=np.asarray(self.qualification['scale'],dtype=float)
        if (self.scale.shape!=(6,) or not np.isfinite(self.scale).all()
                or np.any(self.scale<.7) or np.any(self.scale>1.25) or self.scale[1]!=1.):
            raise CommandRejected('Invalid qualified gravity scale')
        if (tuple(robot.config.mit_kp[j] for j in JOINTS[:6])!=tuple(KP)
                or tuple(robot.config.mit_kd[j] for j in JOINTS[:6])!=tuple(KD)
                or robot.config.gravity_compensation
                or (robot.config.gripper_mit_kp,robot.config.gripper_mit_kd,
                    robot.config.gripper_mit_torque_limit)!=(12.,.05,3.5)):
            raise CommandRejected('Native position/homing configuration changed')
        if sender_factory is None:
            from .native_manual import NativeManualSender
            sender_factory=NativeManualSender
        self.sender=sender_factory(robot)
        self.velocity=EncoderVelocity()
        self.started=self.origin=self.guide=None
        self.release=self.release_target=None
        self.last_frame=None
        self.last_control_at=None
        self.ready=False
        self.last_health={}
        self.fault=None
        self.hold=None
        self.hold_quiet_since=None
        self.home_authorized=False
        self.thermal_return_requested=False

    def snapshot(self):
        result=super().snapshot()
        result.update(manual_ready=self.mode=='manual' and self.ready and not self.fault,
            position_ready=self.mode=='position' and self.release is None,
            runtime_mode=('leader_manual' if self.ready else 'leader_manual_transition_in')
                if self.mode=='manual' else ('follower_position_transition_out'
                if self.release else 'follower_position'),
            manual_transition_timeout_s=20.,position_transition_timeout_s=6.,
            manual_target_source='bounded_spring_deflection',
            manual_pose_state=self.guide.state if self.guide else 'ENTRY',
            last_manual_target_deg=None if self.last_frame is None else self.last_frame[0].tolist(),
            controller=self.trial['controller'],gripper_mode=self.trial.get('gripper_mode','native_hold'),
            calibration_source=self.qualification['source'],software_total_torque_cap=False,
            guidance_fault=self.fault)
        result['thermal_return_requested']=self.thermal_return_requested
        result.update(protective_hold=self.hold is not None,
            hold_ready=self.hold is not None and self.hold_quiet_since is not None
                and time.monotonic()-self.hold_quiet_since>=1.
                and time.monotonic()-self.hold.t>=3.)
        return result

    def _fresh_calibration(self):
        now=time.time()
        stamp=self.qualification['identified_at']
        if not np.isfinite([now,stamp]).all() or stamp>now:
            raise CommandRejected('Guidance calibration identification timestamp is invalid/future')

    def _sample(self):
        result=super().snapshot()
        q=self._validate_measured(result['physical'])
        self.last_health=result['health']
        thermal_pretrip(float(result['health']['temperature_max']),'return_hold')
        return result['sampled_monotonic'],q,result['health']

    def _gravity(self,q):
        model=np.asarray(self.gravity(q),dtype=float)
        caps=np.asarray(self.trial['feedforward_torque_caps_nm'])
        if model.shape!=(6,) or not np.isfinite(model).all() or np.any(np.abs(model)>caps-.25):
            raise CommandRejected('Gravity model outside accepted feedforward envelope')
        ff=model*self.scale
        if np.any(np.abs(ff)>caps):
            raise CommandRejected('Scaled gravity outside accepted feedforward envelope')
        return ff

    def prepare(self,*,epoch,physical,mode):
        # Validation only: a rejected peer prepare must not advance the guide,
        # damping, velocity history, transition clock, or motor packet state.
        self._owner()
        if type(epoch) is not int or epoch<=self.last_epoch or self.pending is not None:
            raise CommandRejected('Stale or overlapping dual-arm transaction')
        if mode not in ('position','manual'):
            raise CommandRejected('Unknown runtime mode')
        if self.hold is not None:
            raise CommandRejected('Guidance is captured; only confirmed home is available')
        target=self._validate_target(physical)
        _,q,health=self._sample()
        if mode=='manual':
            if self.release is not None:
                raise CommandRejected('Cannot enter guidance during position transition')
            self._fresh_calibration()
            self._gravity(q)
            thermal_pretrip(float(health['temperature_max']),'entry')
        else:
            self._validate_tracking(target,q)
        self.pending=(epoch,target.copy(),mode)
        return dict(prepared=epoch)

    def _transmit(self,frame):
        target,ff,kp,kd=frame
        self._validate_target(target)
        passive_gripper=(self.ready and self.trial.get('gripper_mode')=='passive_native_damping'
                         and self.hold is None and self.release is None)
        self.sender.prepare(target,kp=kp,kd=kd,gravity=ff,
            gripper_kp=0. if passive_gripper else self.robot.config.gripper_mit_kp,
            gripper_kd=0. if passive_gripper else self.robot.config.gripper_mit_kd,
            gripper_feedforward_limit=self.robot.config.gripper_mit_torque_limit,
            **({'gripper_motor_kd':.3} if passive_gripper else {}))
        self.sender.send()
        self.last_frame=tuple(np.asarray(v).copy() for v in frame)

    def _manual_frame(self,t,q,health):
        self._fresh_calibration()
        thermal_pretrip(float(health['temperature_max']),'manual')
        ff=self._gravity(q)
        # Parent commits and owner ticks can be adjacent. Preserve the probe's
        # sampling cadence instead of differentiating quantized encoders over
        # a sub-millisecond transaction interval.
        if self.last_control_at is not None and t-self.last_control_at<.015:
            if t<self.last_control_at:
                raise CommandRejected('Non-monotonic guidance time')
            return self.last_frame
        raw,speed=self.velocity.update(t,q)
        self.last_control_at=t
        raw_limit=float(self.trial.get('raw_speed_limit_deg_s',240.))
        filt_limit=float(self.trial.get('filtered_speed_limit_deg_s',180.))
        if np.max(np.abs(raw[:6]))>raw_limit or np.max(np.abs(speed[:6]))>filt_limit:
            raise CommandRejected('Hand-guidance speed guard')
        if self.started is None:
            self._validate_tracking(self.target,q)
            self.started=t
            base=q.copy();base[6]=self.target[6]
            self.origin=(base,self.target.copy(),np.zeros(6),np.array(KP),np.array(KD))
        age=t-self.started
        transition_s=float(self.trial.get('transition_seconds',0.5))
        hold_s=float(self.trial.get('entry_hold_seconds',0.0))
        target_speed=float(self.trial.get('target_speed_deg_s',120.))
        if self.guide is None:
            frame=entry_frame(age,self.origin,ff,transition_seconds=transition_s)
            if age>=transition_s:
                self.guide=SupportedGuidance(frame[0],self.limits,max_speed_deg_s=target_speed)
                if not self.ready and age>=transition_s+hold_s:
                    self.ready=True
                    self.robot.sft_home.emit('supported_manual_ready',controller=self.trial['controller'],
                        calibration_source=self.qualification['source'])
            return frame
        frame=self.guide.frame(t,q,speed,ff,allow_follow=self.ready)
        if not self.ready and age>=transition_s+hold_s:
            self.ready=True
            self.robot.sft_home.emit('supported_manual_ready',controller=self.trial['controller'],
                calibration_source=self.qualification['source'])
        if self.ready and self.trial.get('gripper_mode')=='passive_native_damping':
            tcopy=np.asarray(frame[0],dtype=float).copy()
            tcopy[6]=float(np.clip(q[6],self.limits[6,0],self.limits[6,1]))
            frame=(tcopy,*frame[1:])
        self.robot.sft_home.emit('formal_guidance_sample',physical_deg=q.tolist(),
            target_physical_deg=frame[0].tolist(),feedforward_nm=frame[1].tolist(),
            position_kp=frame[2].tolist(),position_kd=frame[3].tolist(),
            force_proxy_nm=self.guide.force_proxy_nm.tolist(),lock_state=self.guide.state,
            raw_velocity_deg_s=raw.tolist(),encoder_velocity_deg_s=speed.tolist(),health=health)
        return frame

    def _send(self,target,mode):
        if self.hold is not None:
            t,q,_=self._sample()
            if self.last_control_at is None or t-self.last_control_at>=.015:
                _,speed=self.velocity.update(t,q)
                self.last_control_at=t
                self.hold_quiet_since=(t if self.hold_quiet_since is None else self.hold_quiet_since) if np.max(np.abs(speed[:6]))<.6 else None
            frame=self.hold.frame(t);frame[0][6]=self.hold_gripper
            self._transmit(frame)
            return
        if mode=='position' and self.mode!='manual' and self.release is None:
            return super()._send(target,mode)
        t,q,health=self._sample()
        if mode=='manual':
            if self.release is not None:
                raise CommandRejected('Cannot enter guidance during position transition')
            try:
                frame=self._manual_frame(t,q,health)
            except CommandRejected as exc:
                if self.last_frame is None:raise
                self.capture_hold(reason=exc)
                return
            self._transmit(frame)
            return
        self._validate_tracking(target,q)
        if self.release is None:
            if self.last_frame is None:
                raise CommandRejected('No applied guidance frame to capture')
            self.release=CaptureHold(t,q,*self.last_frame)
            self.release_target=target.copy()
            self.release_gripper=self.last_frame[0][6]
            self.ready=False
        else:
            self.release_target=target.copy()
        age=t-self.release.t
        frame=self.release.frame(t)
        frame[0][6]=self.release_gripper
        if age>=.4:
            beta=smooth((age-.4)/.4)
            frame=((1-beta)*frame[0]+beta*self.release_target,*frame[1:])
        self._transmit(frame)
        if age>=.8:
            self._native_position(target)
            self.sender.reset()
            self.started=self.origin=self.guide=self.release=self.release_target=None
            self.velocity=EncoderVelocity()
            self.last_frame=None
            self.last_control_at=None
            self.robot.sft_home.emit('supported_position_ready',physical_deg=target.tolist())

    def _native_position(self,target):
        self.robot.send_action(physical_to_action(target))

    def capture_hold(self,reason=None):
        self._owner()
        if isinstance(reason,ThermalReturnRequired) and (self.fault is None or self.thermal_return_requested):
            self.thermal_return_requested=True
        if self.hold is None:
            t,q,_=self._sample()
            frame=self.last_frame if self.last_frame is not None else (
                self.target.copy(),np.zeros(6),np.array(KP),np.array(KD))
            self.hold=CaptureHold(t,q,*frame)
            self.hold_gripper=frame[0][6]
            self.velocity=EncoderVelocity();self.last_control_at=None
            self.hold_quiet_since=None;self.home_authorized=False;self.ready=False
            self.fault=str(reason) if reason is not None else None
            self.robot.sft_home.emit('guidance_captured',reason=self.fault,
                automatic_thermal_home=self.thermal_return_requested,operator_home_required=not self.thermal_return_requested)
            self._send(self.target,self.mode)
        return dict(captured=True)

    def authorize_home(self):
        self._owner()
        if not self.snapshot()['hold_ready']:
            raise CommandRejected('Captured guidance must settle before home acknowledgement')
        self.home_authorized=True
        self.robot.sft_home.emit('guidance_home_acknowledged',fault=self.fault)
        return dict(home_authorized=True)

    def prepare_shutdown(self,error=None):
        """Complete torque capture before native cleanup; faults inhibit homing.

        Motor/communication faults still go through the existing emergency path.
        Only the user-authorized thermal return bypasses the normal home ack.
        """
        if error is not None or (self.fault is not None and not self.thermal_return_requested):
            self.robot._native_home_inhibited = str(error or self.fault)
            self.home_authorized = False
        if self.last_frame is None:
            return
        if self.thermal_return_requested and not self.home_authorized:
            # User-authorized thermal return is separate from ordinary faults.
            # Retain support until the captured arm has genuinely settled.
            self.capture_hold(reason=ThermalReturnRequired('Automatic thermal return'))
            deadline=time.monotonic()+8.
            while not self.snapshot()['hold_ready']:
                self._send(self.target,self.mode)
                if time.monotonic()>deadline:
                    logging.getLogger(__name__).warning('Thermal capture failed to settle; continuing without inhibiting home')
                    raise CommandRejected('Thermal capture failed to settle')
                time.sleep(.02)
            self.home_authorized=True
            self.robot.sft_home.emit('thermal_home_authorized',source='user_thermal_policy')
        if self.thermal_return_requested and self.home_authorized:
            now,_,_=self._sample()
            frame=self.hold.frame(now);frame[0][6]=self.hold_gripper
            self._transmit(frame)
            self.robot.sft_home.hold_target=frame[0].copy()
            self.ready=False
            return  # The existing lifecycle now performs verified native home.
        t,q,_=self._sample()
        capture=CaptureHold(t,q,*self.last_frame)
        gripper=self.last_frame[0][6]
        final=capture.frame(t+.4)[0];final[6]=gripper
        self._validate_target(final)
        self.robot.sft_home.hold_target=final.copy()
        self.ready=False
        from .native_homing import homing_deadline
        while True:
            with homing_deadline(.4):
                now,_,_=self._sample()
                frame=capture.frame(now);frame[0][6]=gripper
                self._transmit(frame)
            if now-t>=.4:
                break
            time.sleep(.02)

    def after_reset(self):
        super().after_reset()
        self.sender.reset()
        self.velocity=EncoderVelocity()
        self.started=self.origin=self.guide=self.release=self.release_target=None
        self.last_frame=None
        self.last_control_at=None
        self.ready=False
        self.hold=None;self.hold_quiet_since=None;self.home_authorized=False
        self.thermal_return_requested=False
