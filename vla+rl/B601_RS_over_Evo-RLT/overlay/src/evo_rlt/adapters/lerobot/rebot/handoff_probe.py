"""Recorded-pose dual-arm commissioning, without policy/recording permission.

Uses the formal deflection owner with an explicitly unverified model hypothesis
already used by the supervised compensation probe. This does not commission a
gravity frame, total torque bound or profile. Gripper opening is excluded.
"""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time
import numpy as np

from .access import PROJECT_ROOT,require_hardware_available
from .dual_control import B601ArmRuntime,DualRebotControl,physical_to_action,action_to_physical,vector
from .guidance_leader import DeflectionLeaderRuntime
from .guidance_profile import read_profile,qualify
from .joints import JOINTS
from .lifecycle import CommandRejected,ThermalReturnRequired
from .thermal_policy import START_UPPER_EXCLUSIVE_C,AUTO_HOME_C,DRIVER_DISABLE_C
from .manual_control import OperatorMailbox,check_start_temperature
from .position_probe import PositionProbeScope,KP,KD,parked_pose_check

PROFILE='configs/hardware/dual_rebot_deflection_pending.json'
STATIONARY_TOLERANCE_DEG=np.array([1.]*6+[3.0])


def stationary_pose_result(baseline,samples):
    """Compare each arm with its own pre-switch pose, including loaded bias."""
    result=dict(passed=False,tolerance_deg=STATIONARY_TOLERANCE_DEG.tolist(),roles={})
    if baseline is None or len(samples)<2:
        return dict(result,reason='Missing pre-switch or settled final observations')
    for role in ('leader','follower'):
        reference=vector(baseline[role])
        values=np.array([vector(row[role]) for row in samples])
        peak=np.max(np.abs(values-reference),axis=0)
        result['roles'][role]=dict(reference_deg=reference.tolist(),
            final_deg=values[-1].tolist(),peak_absolute_shift_deg=peak.tolist(),
            passed=bool(np.all(peak<=STATIONARY_TOLERANCE_DEG)))
    result['passed']=all(r['passed'] for r in result['roles'].values())
    return result


def repeat_admission(elapsed,temperature,manual_hold,thermal_capture=AUTO_HOME_C):
    if not all(math.isfinite(v) for v in (elapsed,temperature,manual_hold)):
        return 'Invalid repeat admission telemetry'
    if temperature>=thermal_capture-4.:
        return 'Insufficient temperature margin for another cycle'
    if elapsed+16.+manual_hold+4.+3.+.5>=85.:
        return 'Insufficient time margin for another cycle'
    return None


def hand_follow_result(baseline,samples):
    """Relative following evidence, not proof of human contact or release."""
    if baseline is None or len(samples)<2:
        return dict(passed=False,reason='Missing real hand-follow observations')
    motion={r:np.array([vector(s[r])-vector(baseline[r]) for s in samples]) for r in baseline}
    error=np.max(np.abs(motion['follower']-motion['leader']),axis=0)
    excursion=np.ptp(motion['leader'],axis=0)
    # Require movement in both directions on at least one arm joint. Tiny
    # encoder chatter and a completely stationary trial cannot pass.
    reverse=[]
    for i in range(6):
        q=motion['leader'][:,i]
        up=np.max(q-np.minimum.accumulate(q));down=np.max(np.maximum.accumulate(q)-q)
        reverse.append(bool(up>=1. and down>=1.))
    return dict(passed=bool(any(reverse) and np.all(error[:6]<=1.) and error[6]<=3.0),
        peak_relative_following_error_deg=error.tolist(),leader_excursion_deg=excursion.tolist(),
        bidirectional_joints=reverse,tolerance_deg=STATIONARY_TOLERANCE_DEG.tolist())


def hand_follow_guard(baseline,snapshots,control,elbow_excursion=3.,free_range=False,gripper_guidance=False):
    """Reject before a follower transaction can leave the small first-trial range."""
    q=vector(snapshots['leader']['physical'])
    limits=np.array([3.,3.,elbow_excursion,3.,3.,3.])
    if not free_range and np.any(np.abs(q[:6]-vector(baseline['leader'])[:6])>limits):
        return 'Hand-follow excursion exceeds configured trial range'
    if gripper_guidance and not -1.<=q[6]<=270.:
        return 'Gripper trial range exceeded'
    if not gripper_guidance and abs(q[6]-baseline['leader'][6])>3.0:
        return 'Gripper movement is not authorized in hand-follow trial'
    desired=q+control.manual_input_offset
    if not gripper_guidance:desired[6]=control.last_target[6]
    if np.any(desired<control.limits[:,0]) or np.any(desired>control.limits[:,1]):
        return 'Hand-follow input reaches common joint limit'
    return None


class HandFollowTiming:
    """Separate delivery/ready waiting from measured-motion time, not touch sensing."""
    def __init__(self,armed_at,origin,*,gripper_guidance=False):
        self.armed_at=armed_at;self.origin=vector(origin);self.motion_started=None
        self.gripper_guidance=gripper_guidance

    def check(self,now,physical):
        q=vector(physical)
        if self.motion_started is None:
            if now-self.armed_at>=90.:
                return 'No motion within 90-second hand readiness wait; release acknowledgement required'
            if (np.max(np.abs(q[:6]-self.origin[:6]))>=.2
                    or self.gripper_guidance and abs(q[6]-self.origin[6])>=.5):
                self.motion_started=now
        elif now-self.motion_started>=60.:
            return '60-second measured-motion window ended; release acknowledgement required'
        return None


def plan(cycles=1,thermal_capture=AUTO_HOME_C,hand_guidance=False,start_at_zero=False,elbow_excursion=3.,free_range=False,gripper_guidance=False):
    if type(gripper_guidance) is not bool or (gripper_guidance and not (hand_guidance and start_at_zero and free_range)):
        raise ValueError('Gripper guidance requires explicit zero-start free hand trial')
    if type(free_range) is not bool or (free_range and not (hand_guidance and start_at_zero and elbow_excursion==3.)):
        raise ValueError('Free range requires zero-start hand guidance without an elbow override')
    if isinstance(elbow_excursion,bool) or elbow_excursion not in (3.,12.) or (elbow_excursion!=3. and not (hand_guidance and start_at_zero)):
        raise ValueError("Expanded elbow range requires zero-start hand guidance and 12 degrees")
    if type(start_at_zero) is not bool or (start_at_zero and not hand_guidance):
        raise ValueError('Zero start requires supervised hand guidance')
    if type(hand_guidance) is not bool or (hand_guidance and cycles!=1):
        raise ValueError('Hand guidance requires exactly one cycle')
    if type(cycles) is not int or cycles not in (1,2):
        raise ValueError('Handoff accepts one or two cycles within unchanged guards')
    if isinstance(thermal_capture,bool) or thermal_capture not in (53.,55.,AUTO_HOME_C):
        raise ValueError('Thermal capture must be 65 C, or an explicitly selected conservative 53/55 C')
    from .load_hold import load_plan
    p=read_profile(PROFILE)
    pose=load_plan()
    return dict(controller=p['controller'],reference_deg=[0.]*7 if start_at_zero else pose['reference'],
        automatic_only=not hand_guidance,hand_guidance=hand_guidance,
        start_at_zero=start_at_zero,zero_settle_seconds=2.,
        hand_follow_max_seconds=60.,hand_readiness_wait_seconds=90.,motion_start_threshold_deg=.2,
        free_range=free_range,hand_follow_excursion_deg=None if free_range else [3.,3.,elbow_excursion,3.,3.,3.],release_observation_seconds=2.,
        visual_clearance_required=not start_at_zero,
        zero_start_path_confirmation_required=start_at_zero,
        approach_seconds=0. if start_at_zero else 36.,entry_seconds=16.,
        requested_cycles=cycles,manual_hold_seconds=5. if cycles==1 else 1.,release_seconds=4.,final_hold_seconds=3.,
        total_time_limit_seconds=190. if start_at_zero else (225. if hand_guidance else 85.),
        owner_scope_limit_seconds=205. if start_at_zero else (240. if hand_guidance else 100.),
        repeat_start_temperature_below_c=thermal_capture-4.,
        baseline_policy=('each arm measured pose at explicit release acknowledgement' if hand_guidance
            else 'same original pre-switch measured pose for every cycle'),
        start_max_temperature_c=START_UPPER_EXCLUSIVE_C,start_exclusive=True,thermal_capture_c=thermal_capture,
        automatic_thermal_home_c=AUTO_HOME_C,
        alignment_tolerance_deg=[5.]*7,
        stationary_pose_tolerance_deg=STATIONARY_TOLERANCE_DEG.tolist(),
        gripper_guidance=gripper_guidance,
        gripper=('passive native damping on leader; follower position; registered motor range -1..270 deg, empty jaws only' if gripper_guidance else 'native hold only; opening not authorized'),
        model_frame='unverified identity hypothesis, as in the qualified probe',
        policy_enabled=False,training_eligible=False,production_gate_changed=False)


class HandoffScope(PositionProbeScope):
    def __init__(self,robot,role):
        super().__init__(robot,role)
        from .load_hold import load_plan
        pose=load_plan();ref=np.asarray(pose['reference']);mid=np.asarray(pose['intermediate'])
        physical=np.array([robot.config.joint_limits[j] for j in JOINTS])
        self.bounds=np.column_stack((np.maximum(physical[:,0],np.minimum.reduce([ref,mid,np.zeros(7)])-5.),
                                     np.minimum(physical[:,1],np.maximum.reduce([ref,mid,np.zeros(7)])+5.)))
        self.bounds[6]=[min(0.,ref[6])-3.0,max(0.,ref[6])+3.0]
        self.pending=None
        self.capture_only=False
        self.deadline=None
        self.gravity=None
        if role=='leader':
            from .compensation_probe import CompensationProbeScope
            # Validates registered UID/zero/URDF and constructs the same audited
            # candidate model. It is not attached as an alternate driver scope.
            self.gravity=CompensationProbeScope(robot,role,stage='official-free').gravity

    def bind(self,hand_guidance=False,start_at_zero=False,free_range=False,gripper_guidance=False):
        if type(gripper_guidance) is not bool or (gripper_guidance and not (hand_guidance and start_at_zero and free_range)):
            raise ValueError("Gripper scope requires zero-start free hand trial")
        self.gripper_guidance=gripper_guidance
        if type(free_range) is not bool or (free_range and not (hand_guidance and start_at_zero)):
            raise ValueError("Free range requires zero-start hand guidance")
        if type(hand_guidance) is not bool:raise ValueError('Hand guidance must be boolean')
        if type(start_at_zero) is not bool or (start_at_zero and not hand_guidance):
            raise ValueError('Zero start requires supervised hand guidance')
        if self.deadline is not None:raise CommandRejected('Handoff scope already bound')
        if free_range:
            self.bounds[:6]=np.array([self.robot.config.joint_limits[j] for j in JOINTS[:6]])
        if gripper_guidance:self.bounds[6]=[max(-1.,self.robot.config.joint_limits[JOINTS[6]][0]),min(270.,self.robot.config.joint_limits[JOINTS[6]][1])]
        self.deadline=time.monotonic()+(205. if start_at_zero else (240. if hand_guidance else 100.))

    def check_startup_pose(self,q):
        return parked_pose_check(q,wrist_yaw_tolerance_deg=10.)

    def authorize(self,target,ff,kp,kd,*,passive_gripper=False):
        if passive_gripper and not (self.role=='leader' and getattr(self,'gripper_guidance',False)):
            raise CommandRejected("Passive gripper needs the leader trial scope")
        self.passive_gripper=passive_gripper
        from .deflection_guide import LIGHT_KD
        if self.pending is not None or self.current is not None:
            raise CommandRejected('Overlapping handoff frame')
        q=vector(target);ff=np.asarray(ff);kp=np.asarray(kp);kd=np.asarray(kd)
        if any(v.shape!=(6,) or not np.isfinite(v).all() for v in (ff,kp,kd)):
            raise CommandRejected('Invalid handoff frame')
        if self.deadline is None or (time.monotonic()>self.deadline and not self.capture_only):
            raise CommandRejected('Handoff trial duration expired')
        if np.any(q<self.bounds[:,0]) or np.any(q>self.bounds[:,1]):
            raise CommandRejected('Handoff target outside recorded-pose commissioning envelope')
        if (not np.allclose(kp,KP,rtol=0,atol=1e-9) or np.any(kd<np.asarray(LIGHT_KD)-1e-9)
                or np.any(kd>np.asarray(KD)+1e-9) or np.any(np.abs(ff)>[36,36,36,14,14,14])):
            raise CommandRejected('Handoff changed native stiffness or accepted damping/feedforward bounds')
        if self.role=='follower' and (np.any(ff!=0) or not np.array_equal(kd,KD)):
            raise CommandRejected('Follower handoff scope requires native position control')
        self.pending=(q.copy(),ff.copy(),kp.copy(),kd.copy())

    def position(self,target):
        self.authorize(target,np.zeros(6),np.array(KP),np.array(KD))

    def validate_target(self,q):
        if self.pending is None or not np.allclose(q,self.pending[0],rtol=0,atol=1e-9):
            raise CommandRejected('Handoff requires a complete authorized frame')

    def validate_prepared(self,q,kp,kd,gravity,gripper):
        self.validate_target(q)
        if (not all(np.allclose(a,b,rtol=0,atol=1e-9) for a,b in
                zip((gravity,kp,kd),self.pending[1:])) or not math.isfinite(gripper) or abs(gripper)>3.5 or (getattr(self,'passive_gripper',False) and gripper!=0.)):
            raise CommandRejected('Handoff sender changed authorized parameters')

    @contextmanager
    def command(self,action):
        try:
            with super().command(action):yield
        finally:self.pending=None

    def motor_command(self,name,method,args,kwargs):
        if self.current is None or self.pending is None or method!='send_mit' or kwargs or len(args)!=5 or name not in JOINTS:
            raise CommandRejected('Handoff raw motor command outside authorized frame')
        i=JOINTS.index(name);p,v,kp,kd,tau=np.asarray(args,dtype=float)
        if not np.isfinite([p,v,kp,kd,tau]).all():raise CommandRejected('Nonfinite handoff packet')
        valid=(p==v==kp==0 and kd==(.3 if getattr(self,'passive_gripper',False) else 1.5)
            and (tau==0 if getattr(self,'passive_gripper',False) else abs(tau)<=3.5)) if i==6 else (
            abs(p-math.radians(self.current[i]))<1e-9 and v==0
            and abs(kp-self.pending[2][i])<1e-9 and abs(kd-self.pending[3][i])<1e-9
            and abs(tau-self.pending[1][i])<1e-9)
        if not valid:raise CommandRejected('Handoff packet differs from the authorized native frame')


class ProbeFollower(B601ArmRuntime):
    def _send(self,target,mode):
        if mode!='position':raise CommandRejected('Follower cannot enter manual mode')
        self.robot._handoff_probe.position(target)
        super()._send(target,mode)

    def capture_hold(self,reason=None):
        self.robot._handoff_probe.capture_only=True
        return super().capture_hold(reason=reason)


class ProbeLeader(DeflectionLeaderRuntime):
    def __init__(self,*args,gripper_guidance=False,**kwargs):
        if type(gripper_guidance) is not bool:
            raise ValueError('Gripper guidance must be boolean')
        super().__init__(*args,**kwargs)
        if gripper_guidance and not getattr(self.robot._handoff_probe,'gripper_guidance',False):
            raise CommandRejected('Gripper guidance requires the matching bounded probe scope')
        self.gripper_guidance=gripper_guidance

    def prepare(self,*,epoch,physical,mode):
        if self.gripper_guidance and self.hold is not None:
            # An owner tick can capture BETWEEN parent snapshot and prepare.
            # Acknowledge only an unchanged holding transaction. Never resume
            # hand guidance or apply the newly requested target/mode. The next
            # parent snapshot will capture the peer and ask for home consent.
            self._owner()
            if type(epoch) is not int or epoch<=self.last_epoch or self.pending is not None:
                raise CommandRejected('Stale or overlapping captured transaction')
            if mode not in ('manual','position'):
                raise CommandRejected('Unknown captured transaction mode')
            self._validate_target(physical)
            self.pending=(epoch,self.target.copy(),self.mode)
            self.robot.sft_home.emit('captured_transaction_held',epoch=epoch,requested_mode=mode)
            return dict(prepared=epoch,captured=True)
        return super().prepare(epoch=epoch,physical=physical,mode=mode)

    def snapshot(self):
        result=super().snapshot()
        if self.gripper_guidance:
            result.update(gripper_guidance=True,
                gripper_mode='passive_native_damping' if self.ready and self.hold is None and self.release is None else 'native_hold',
                gripper_trial_range_deg=[-1.,270.],gripper_empty_trial=True)
        return result

    def _manual_frame(self,t,q,health):
        frame=super()._manual_frame(t,q,health)
        if self.gripper_guidance and self.ready:
            # Passive master jaw: no position spring or host torque assistance.
            # Installed native sender retains positive motor Kd=1.5.
            if not -1.<=q[6]<=270.:
                raise CommandRejected('Gripper trial physical range exceeded')
            raw,speed=self.velocity.raw,self.velocity.filtered
            if abs(raw[6])>90. or abs(speed[6])>60.:
                raise CommandRejected('Gripper hand speed guard')
            frame[0][6]=q[6]
        return frame

    def _send(self,target,mode):
        if mode=='position' and self.mode!='manual' and self.release is None and self.hold is None:
            self.robot._handoff_probe.position(target)
        super()._send(target,mode)

    def _transmit(self,frame):
        free=self.gripper_guidance and self.ready and self.hold is None and self.release is None
        self.robot._handoff_probe.authorize(*frame,passive_gripper=free)
        if not self.gripper_guidance:
            return super()._transmit(frame)
        target,ff,kp,kd=frame
        self.sender.prepare(target,kp=kp,kd=kd,gravity=ff,
            gripper_kp=0. if free else self.robot.config.gripper_mit_kp,
            gripper_kd=0. if free else self.robot.config.gripper_mit_kd,
            gripper_feedforward_limit=self.robot.config.gripper_mit_torque_limit,
            **({'gripper_motor_kd':.3} if free else {}))
        self.sender.send()
        self.last_frame=tuple(np.asarray(v).copy() for v in frame)
        self.robot.sft_home.emit('gripper_probe_frame',passive=free,
            target_physical_deg=float(target[6]),native_motor_kd=.3 if free else 1.5)

    def _native_position(self,target):
        self.robot._handoff_probe.position(target)
        super()._native_position(target)

    def capture_hold(self,reason=None):
        self.robot._handoff_probe.pending=None
        self.robot._handoff_probe.capture_only=True
        if self.gripper_guidance and self.hold is None and self.last_frame is not None:
            _,q,_=self._sample()
            # Arrest at the actual aperture, including a human crossing the
            # small trial range. This admits only captured holding, never new
            # free movement; the runtime permanently rejects normal prepare.
            if not self.limits[6,0]<=q[6]<=self.limits[6,1]:
                raise CommandRejected('Cannot capture invalid gripper pose')
            self.robot._handoff_probe.bounds[6,0]=min(self.robot._handoff_probe.bounds[6,0],q[6])
            self.robot._handoff_probe.bounds[6,1]=max(self.robot._handoff_probe.bounds[6,1],q[6])
            self.last_frame[0][6]=q[6]
        return super().capture_hold(reason=reason)

    def prepare_shutdown(self,error=None):
        self.robot._handoff_probe.pending=None
        self.robot._handoff_probe.capture_only=True
        super().prepare_shutdown(error)


def owner_factory(spec,emit,stop):
    from .lifecycle import make_follower
    from .registered_arm import registration
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    arm=registration(spec.role)
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],can_adapter='socketcan',
        calibration_dir=arm['calibration'].parent,cameras={})
    return make_follower(cfg,emit,registered_role=spec.role,lock_owned=True,stop_event=stop,
        operation='handoff_probe',startup_reason='handoff_probe_startup',startup_temperature_limit_c=START_UPPER_EXCLUSIVE_C,
        accept_current_zero_once=spec.options.get('accept_current_zero_once',False))


def runtime_factory(robot,spec):
    robot._handoff_probe.bind(hand_guidance=spec.options.get('hand_guidance',False),
        start_at_zero=spec.options.get('start_at_zero',False),free_range=spec.options.get('free_range',False),
        gripper_guidance=spec.options.get('gripper_guidance',False))
    if spec.role=='follower':return ProbeFollower(robot,spec.role)
    data=read_profile(PROFILE)
    data['calibration_run']=spec.options['calibration_run']
    data['qualified_calibration']=qualify(data)
    return ProbeLeader(robot,spec.role,trial=data,gravity=robot._handoff_probe.gravity,
        gripper_guidance=spec.options.get('gripper_guidance',False))


def execute(directory,calibration_run,*,accept_current_zero_once=False,cycles=1,thermal_capture=AUTO_HOME_C,hand_guidance=False,start_at_zero=False,elbow_excursion=3.,free_range=False,gripper_guidance=False):
    from .dual_session import ArmOwner,DualArmSession
    from .maintenance import preflight
    from .registered_arm import registration
    from .reference_dose import recipe
    details=plan(cycles,thermal_capture,hand_guidance,start_at_zero,elbow_excursion,free_range,gripper_guidance)
    if start_at_zero and accept_current_zero_once:
        raise ValueError('Zero-start guidance requires normal verified native startup home')
    require_hardware_available('handoff_probe')
    data=read_profile(PROFILE)
    source=Path(calibration_run).resolve()
    data['calibration_run']=str(source.relative_to(PROJECT_ROOT))
    qualified=qualify(data)
    before=preflight();check_start_temperature(before)
    if any(row['blockers'] for row in before.values()):raise CommandRejected('Handoff disabled preflight rejected')
    for row in before.values():parked_pose_check([row['samples'][-1][i]['position_deg'] for i in range(1,8)],wrist_yaw_tolerance_deg=10.)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    (directory/'preflight.json').write_text(json.dumps(before,indent=2))
    (directory/'plan.json').write_text(json.dumps(dict(details,qualified_calibration=qualified),indent=2))
    print('HANDOFF_RUN '+str(directory),flush=True)
    mailbox=OperatorMailbox(directory);events=(directory/'events.jsonl').open('x',buffering=1)
    def emit(event,**fields):events.write(json.dumps(dict(time=time.time(),event=event,**fields),default=str)+'\n')
    owners=[ArmOwner(role,registration(role)['interface'],owner_factory,factory_receives_stop=True,
        runtime_factory=runtime_factory,options={'calibration_run':data['calibration_run'],
            'accept_current_zero_once':accept_current_zero_once,'hand_guidance':hand_guidance,
            'start_at_zero':start_at_zero,'free_range':free_range,'gripper_guidance':gripper_guidance}) for role in ('follower','leader')]
    pair=DualArmSession(owners,output_dir=directory/'owners')
    error=None;completed=False;captured=False;started=time.monotonic();phase='startup'
    baseline=None;settled_samples=[];cycle_samples=[];cycle_results=[];cycle=0
    hand_baseline=None;hand_samples=[];release_baseline=None;release_samples=[];release_ack=False
    hand_timing=None;motion_logged=False
    zero_samples=[]
    try:
        pair.open();control=DualRebotControl(pair,alignment_tolerance_deg=[5.]*7,event=emit)
        started=phase_started=time.monotonic();phase='zero_settle' if start_at_zero else 'approach'
        while True:
            now=time.monotonic();elapsed=now-started
            snapshots=pair.runtime_exchange('snapshot')
            temperature=max(float(v['health']['temperature_max']) for v in snapshots.values())
            leader=snapshots['leader']
            emit('handoff_sample',phase=phase,cycle=cycle,elapsed_s=elapsed,temperature_max_c=temperature,
                physical_deg={r:v['physical'] for r,v in snapshots.items()},
                commanded_physical_deg={r:v['commanded_physical'] for r,v in snapshots.items()},
                runtime_mode=leader.get('runtime_mode'),manual_ready=leader.get('manual_ready'),
                position_ready=leader.get('position_ready'),protective_hold=leader.get('protective_hold'))
            if temperature>=DRIVER_DISABLE_C:
                from .feedback import MotorFeedbackError
                raise MotorFeedbackError(f'Driver disable temperature reached: {temperature:g} C')
            if not captured and (temperature>=AUTO_HOME_C or leader.get('thermal_return_requested')):
                reason=ThermalReturnRequired(f'Automatic handoff thermal return at {temperature:g} C')
                control._automatic_thermal_return(reason)
                raise reason
            if not captured and (temperature>=details['thermal_capture_c'] or leader.get('protective_hold') or elapsed>=details['total_time_limit_seconds']):
                error=error or leader.get('guidance_fault') or 'Handoff thermal/time pretrip'
                pair.runtime_exchange('capture_hold',{'leader':{'reason':error},'follower':{'reason':error}})
                captured=True;phase='captured_hold'
            if captured:
                allowed=['home'] if leader.get('hold_ready') else []
            else:
                allowed=['home']+(['clear'] if phase=='clearance_hold' else [])
                if hand_guidance:
                    if phase=='ready_hand':allowed+=['push']
                    if phase=='hand_follow':allowed+=['released']
            mailbox.status(phase,cycle=cycle,requested_cycles=cycles,allowed_actions=allowed,elapsed_s=elapsed,
                start_at_zero=start_at_zero,
                temperature_max_c=temperature,physical_deg={r:v['physical'] for r,v in snapshots.items()},
                manual_ready=leader.get('manual_ready'),position_ready=leader.get('position_ready'),
                hand_motion_started=None if hand_timing is None else hand_timing.motion_started,
                fault=error,automatic_only=not hand_guidance)
            command=mailbox.poll(allowed)
            if command=='push' and hand_guidance:
                hand_baseline={r:vector(v['physical']).tolist() for r,v in snapshots.items()}
                emit('hand_follow_started',physical_deg=hand_baseline)
                hand_timing=HandFollowTiming(time.monotonic(),hand_baseline['leader'],gripper_guidance=gripper_guidance)
                phase='hand_follow';phase_started=time.monotonic()
            if command=='released' and hand_guidance:
                release_ack=True
                release_baseline={r:vector(v['physical']).tolist() for r,v in snapshots.items()}
                emit('hand_release_acknowledged',physical_deg=release_baseline)
                phase='release_observation';phase_started=time.monotonic()
            if command=='clear':
                baseline={r:vector(v['physical']).tolist() for r,v in snapshots.items()}
                emit('stationary_pose_baseline',physical_deg=baseline)
                control.begin_manual_control(True)
                cycle=1
                phase='manual_transition';phase_started=time.monotonic()
            if command=='home':
                if not captured:
                    pair.runtime_exchange('capture_hold');captured=True;phase='return_hold'
                    # This command was a fresh hands-off/path-clear acknowledgement.
                else:
                    pair.runtime_exchange('authorize_home');break
            if captured:
                if phase=='return_hold' and leader.get('hold_ready'):
                    pair.runtime_exchange('authorize_home');break
                time.sleep(.02);continue
            age=now-phase_started
            if phase=='zero_settle':
                from .lifecycle import check_existing_zero
                for status in snapshots.values():check_existing_zero(status['physical'])
                zero_samples.append({r:vector(v['physical']).tolist() for r,v in snapshots.items()})
                if age>=details['zero_settle_seconds']:
                    if any(np.max(np.ptp(np.array([s[r] for s in zero_samples]),axis=0))>.2 for r in snapshots):
                        error='Zero-start pose is not stationary'
                        pair.runtime_exchange('capture_hold',{'leader':{'reason':error},'follower':{'reason':error}})
                        captured=True;phase='captured_hold';continue
                    baseline=zero_samples[-1]
                    emit('zero_start_verified',physical_deg=baseline,automatic_lift=False)
                    emit('stationary_pose_baseline',physical_deg=baseline)
                    control.begin_manual_control(True);cycle=1
                    phase='manual_transition';phase_started=time.monotonic()
            elif phase=='approach':
                target=np.asarray(recipe(min(age,32.))[0])
                control.send_policy_action(physical_to_action(target))
                if age>=36.:
                    phase='clearance_hold';phase_started=time.monotonic()
            elif phase=='manual_transition':
                if leader.get('manual_ready'):
                    control.complete_manual_control()
                    phase='ready_hand' if hand_guidance else 'manual_hold';phase_started=now
                elif age>20.:
                    error='Manual entry did not settle'
                    pair.runtime_exchange('capture_hold',{'leader':{'reason':error},'follower':{'reason':error}})
                    captured=True;phase='captured_hold'
            elif phase in ('hand_follow','release_observation'):
                reason=hand_follow_guard(hand_baseline,snapshots,control,elbow_excursion,free_range,gripper_guidance)
                if phase=='hand_follow':
                    reason=reason or hand_timing.check(now,snapshots['leader']['physical'])
                    if hand_timing.motion_started is not None and not motion_logged:
                        emit('hand_motion_started',elapsed_s=elapsed,
                            readiness_wait_s=hand_timing.motion_started-hand_timing.armed_at)
                        motion_logged=True
                if reason:
                    error=reason
                    pair.runtime_exchange('capture_hold',{'leader':{'reason':error},'follower':{'reason':error}})
                    captured=True;phase='captured_hold'
                    continue
                sample={r:vector(v['physical']).tolist() for r,v in snapshots.items()}
                hand_samples.append(sample)
                action=action_to_physical(control.get_action())
                if not gripper_guidance:action[6]=control.last_target[6]
                control.send_manual_action(physical_to_action(action))
                if phase=='release_observation':
                    release_samples.append(sample)
                    if age>=details['release_observation_seconds']:
                        # Release acknowledgement includes hands off and clear
                        # return path. Finish the existing fade and native home.
                        baseline=release_baseline
                        control.begin_manual_control(False)
                        phase='position_transition';phase_started=time.monotonic()
            elif phase=='manual_hold':
                control.send_manual_action(control.get_action())
                if age>=details['manual_hold_seconds']:
                    control.begin_manual_control(False)
                    phase='position_transition';phase_started=time.monotonic()
            elif phase=='position_transition':
                if leader.get('position_ready'):
                    control.complete_manual_control()
                    phase='position_hold';phase_started=now
                elif age>6.:
                    error='Position release did not settle'
                    pair.runtime_exchange('capture_hold',{'leader':{'reason':error},'follower':{'reason':error}})
                    captured=True;phase='captured_hold'
            elif phase=='position_hold':
                if age>=1.:
                    sample={r:vector(v['physical']).tolist() for r,v in snapshots.items()}
                    settled_samples.append(sample);cycle_samples.append(sample)
                if age>=3.:
                    result=dict(cycle=cycle,**stationary_pose_result(baseline,cycle_samples))
                    cycle_results.append(result);emit('stationary_cycle_result',**result)
                    if not result['passed']:
                        error='Stationary pose drift exceeds acceptance tolerance';break
                    if cycle>=cycles:
                        completed=True;break  # preauthorized automatic home
                    error=repeat_admission(time.monotonic()-started,temperature,details['manual_hold_seconds'],details['thermal_capture_c'])
                    if error is not None:
                        emit('repeat_not_started',reason=error,completed_cycles=cycle);break
                    control.begin_manual_control(True)
                    cycle+=1;cycle_samples=[]
                    phase='manual_transition';phase_started=time.monotonic()
            time.sleep(.02)
    except BaseException as exc:
        error=error or f'{type(exc).__name__}: {exc}'
        emit('handoff_failed',error=error)
    finally:
        mailbox.status('cleanup',allowed_actions=[],fault=error,automatic_only=not hand_guidance)
        pair.close();events.close()
    after=preflight();(directory/'postflight.json').write_text(json.dumps(after,indent=2))
    disabled=all(not r['blockers'] and all(m['mode']==0 and m['flags']==0 for m in r['samples'][-1].values()) for r in after.values())
    homes={}
    for role in ('leader','follower'):
        rows=[json.loads(line) for line in (directory/'owners'/(role+'.jsonl')).read_text().splitlines()]
        homes[role]=any(r['event']=='home_verified' and r.get('reason')=='shutdown'
            and r.get('result',{}).get('zero_verified') is True for r in rows)
    report=dict(automatic_switch_passed=bool(completed and error is None and disabled and all(homes.values())),error=error,
        final_all_disabled=disabled,hand_guidance_tested=bool(hand_samples),gripper_opening_tested=bool(gripper_guidance and hand_samples and np.ptp([v['leader'][6] for v in hand_samples])>=5.),
        shutdown_home_verified=homes,production_gate_changed=False,output_directory=str(directory))
    report['stationary_pose']=stationary_pose_result(baseline,settled_samples)
    report.update(requested_cycles=cycles,completed_cycles=len(cycle_results),cycle_results=cycle_results)
    report['acceptance_passed']=report['automatic_switch_passed'] and report['stationary_pose']['passed']
    if hand_guidance:
        report['hand_follow']=hand_follow_result(hand_baseline,hand_samples)
        report['release_hold']=stationary_pose_result(release_baseline,release_samples)
        report['release_acknowledged']=release_ack
        report['motion_started']=motion_logged
        report['acceptance_passed']=bool(report['acceptance_passed'] and release_ack
            and report['hand_follow']['passed'] and report['release_hold']['passed'])
    (directory/'summary.json').write_text(json.dumps(report,indent=2))
    return report
