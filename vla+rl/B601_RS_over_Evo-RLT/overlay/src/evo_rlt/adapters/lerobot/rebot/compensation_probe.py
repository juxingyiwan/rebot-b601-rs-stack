"""Bounded native gravity A/B commissioning with original position gains.

The installed URDF/dynamics and installed native MIT sender are reused. The
identity motor/model frame is a tested hypothesis, never silently approved.
"""

from .feedback import TEMPERATURE_LIMIT_C
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .joints import JOINTS
from .lifecycle import CommandRejected
from .position_probe import KP, KD, SCALE, PositionProbeScope, sample_check, preflight_pose, TRACKING_ERROR_DEG

DURATION_S = 54.
ANCHOR = np.array([0., .5, .5, 0., 0., 0., 0.])
FF_CAPS = np.array([0., .2, .8, 0., 0., 0.])
STAGES = (
    (10.,12.,'shoulder_ramp5',1,0.,.05), (12.,16.,'shoulder_5',1,.05,.05),
    (16.,18.,'shoulder_ramp10',1,.05,.1), (18.,22.,'shoulder_10',1,.1,.1),
    (22.,24.,'shoulder_off',1,.1,0.),
    (28.,30.,'elbow_ramp5',2,0.,.05), (30.,34.,'elbow_5',2,.05,.05),
    (34.,36.,'elbow_ramp10',2,.05,.1), (36.,40.,'elbow_10',2,.1,.1),
    (40.,42.,'elbow_off',2,.1,0.),
)


def smooth(x):
    return (1.-math.cos(math.pi*float(np.clip(x,0.,1.))))/2.


def recipe(elapsed, stage='low'):
    if stage == 'soft-hold':
        from .soft_hold import recipe as soft_recipe
        return soft_recipe(elapsed)[:4]
    if stage == 'reference-dose':
        from .reference_dose import recipe as dose_recipe
        return dose_recipe(elapsed)
    if stage == 'load-hold':
        from .load_hold import recipe as held_recipe
        return held_recipe(elapsed)
    if stage == 'clearance':
        from .clearance_probe import recipe as clearance_recipe
        return clearance_recipe(elapsed)
    if stage == 'baseline':
        from .compensation_sweep import baseline_recipe
        return baseline_recipe(elapsed)
    if stage == 'sweep':
        from .compensation_sweep import recipe as sweep_recipe
        return sweep_recipe(elapsed)
    if not math.isfinite(elapsed) or not 0 <= elapsed <= DURATION_S:
        raise CommandRejected('Compensation probe exceeded the fixed test duration')
    target = ANCHOR*(smooth(elapsed/6.) if elapsed<6. else
                     1.-smooth((elapsed-46.)/6.) if elapsed>=46. else 1.)
    for start,end,name,axis,a,b in STAGES:
        if start <= elapsed < end:
            return target,axis,a+(b-a)*smooth((elapsed-start)/(end-start)),name
    name = ('approach' if elapsed<6 else 'baseline' if elapsed<10 else
            'neutral1' if elapsed<28 else 'neutral2' if elapsed<46 else
            'return' if elapsed<52 else 'finish')
    return target,None,0.,name


def plan_summary(*, execute=False, stage='low'):
    if stage == 'soft-hold':
        from .soft_hold import plan
        return plan(execute=execute)
    if stage == 'reference-dose':
        from .reference_dose import plan
        return plan(execute=execute)
    if stage == 'load-hold':
        from .load_hold import plan
        return plan(execute=execute)
    if stage == 'clearance':
        from .clearance_probe import plan
        return plan(execute=execute)
    if stage == 'baseline':
        from .compensation_sweep import BASELINE_DURATION_S
        return dict(execute=execute,stage=stage,duration_s=BASELINE_DURATION_S,
            target_bounds_deg=[0,1.,1.,.5,0,0,0],feedforward_caps_nm=[0.]*6,
            position_kp=list(KP),position_kd=list(KD),
            recipe='native PD only: shoulder, elbow and wrist bidirectional baseline',
            compensation_applied=False,gravity_reference_verified=False,
            stop=dict(tracking_error_deg=list(TRACKING_ERROR_DEG),encoder_speed_deg_s=2.,temperature_c=TEMPERATURE_LIMIT_C),
            exit='existing verified native home on both arms before disable')
    if stage == 'sweep':
        from .compensation_sweep import DURATION_S as duration, CAPS
        return dict(execute=execute, stage=stage, duration_s=duration, baseline_required=True, gravity_reference_required=True,
            leader_pose_deg=ANCHOR.tolist(), target_bounds_deg=[0,1.,1.,.5,0,0,0],
            feedforward_caps_nm=CAPS.tolist(), position_kp=list(KP), position_kd=list(KD),
            recipe='paired baseline/25/50/100 percent on shoulder, elbow, wrist; combined full hold',
            stop=dict(tracking_error_deg=list(TRACKING_ERROR_DEG), error_increase_deg=.12, sustained_error_increase_s=.4,encoder_speed_deg_s=2.,temperature_c=TEMPERATURE_LIMIT_C))
    return dict(execute=execute, test='native gravity A/B, 5/10 percent',
        duration_s=DURATION_S, leader_pose_deg=ANCHOR.tolist(), follower_pose_deg=[0.]*7,
        feedforward_caps_nm=FF_CAPS.tolist(), position_kp=list(KP), position_kd=list(KD),
        stop=dict(tracking_error_deg=list(TRACKING_ERROR_DEG), error_increase_deg=.12,
                  sustained_error_increase_s=.4, encoder_speed_deg_s=2.),
        frame='unverified identity hypothesis; no calibration or automatic approval',
        exit='existing verified native home on both arms before disable')


class CompensationProbeScope(PositionProbeScope):
    stage='low'

    @property
    def duration(self):
        from .compensation_sweep import DURATION_S as sweep_duration, BASELINE_DURATION_S
        if self.stage in ('official-basic','official-free'):
            from .official_basic import DURATION_S as official_duration
            return official_duration
        if self.stage=='soft-hold':
            from .soft_hold import DURATION_S as soft_duration
            return soft_duration
        if self.stage=='reference-dose':
            from .reference_dose import DURATION_S as dose_duration
            return dose_duration
        if self.stage=='load-hold':
            from .load_hold import DURATION_S as held_duration
            return held_duration
        if self.stage=='clearance':
            from .clearance_probe import DURATION_S as clearance_duration
            return clearance_duration
        if self.stage=='baseline':return BASELINE_DURATION_S
        return sweep_duration if self.stage=='sweep' else DURATION_S

    @property
    def ff_caps(self):
        from .compensation_sweep import CAPS
        if self.stage in ('official-basic','official-free'):
            from .official_basic import manual_ff_caps
            return manual_ff_caps(free=self.stage=='official-free')
        if self.stage=='soft-hold':
            from .soft_hold import CAPS as soft_caps
            return soft_caps
        if self.stage=='reference-dose':
            from .reference_dose import CAPS as dose_caps
            return dose_caps
        if self.stage in ('baseline','clearance','load-hold'):return np.zeros(6)
        return CAPS if self.stage=='sweep' else FF_CAPS

    def __init__(self, robot, role, *, stage='low', baseline=None):
        if role != 'leader':
            raise CommandRejected('Only the registered leader may receive test feedforward')
        if stage not in ('low','sweep','baseline','clearance','load-hold','reference-dose','soft-hold','official-basic','official-free'):
            raise CommandRejected('Unknown compensation commissioning stage')
        self.stage=stage
        if stage=='sweep':
            from .compensation_sweep import validate_baseline
            self.baseline_evidence=validate_baseline(baseline)
        super().__init__(robot,role)
        if stage in ('soft-hold','official-basic','official-free'):
            from .load_hold import load_plan
            load_plan()
            if stage=='soft-hold':
                from .soft_hold import State
                self.soft_state=State()
        if stage=='reference-dose':
            from .load_hold import load_plan
            from .reference_dose import DoseState
            load_plan();self.dose_state=DoseState();self.dose_baseline_emitted=False
        if stage=='load-hold':
            from .load_hold import load_plan
            load_plan()
            self.gravity=lambda q:np.zeros(6)
            self.pending=None
            return
        from .access import PROJECT_ROOT
        from .registered_arm import registration
        from .dual_control import DriverGravity
        from .gravity_reference import GravityFrame, load_gravity_reference
        reference=json.loads((PROJECT_ROOT/'configs/hardware/rebot_gravity_reference.json').read_text())
        arm=registration(role)
        if (hashlib.sha256(Path(robot.config.gravity_urdf_path).read_bytes()).hexdigest()!=reference['urdf_sha256']
                or reference['roles'][role]['motor_identities']!=arm['motor_identities']
                or reference['roles'][role]['calibration_sha256']!=arm['calibration_sha256']
                or hashlib.sha256((PROJECT_ROOT/'assets/calibration/dual_rebot/current_zero_20261119.json').read_bytes()).hexdigest()!=reference['zero_reference_sha256']):
            raise CommandRejected('Compensation candidate identity, zero or model changed')
        frame = (load_gravity_reference(role, robot.config.gravity_urdf_path) if stage=='sweep'
                 else GravityFrame((1.,)*6,(0.,)*6))
        self.gravity=DriverGravity(robot,frame=frame)
        self.pending=None

    def check_startup_pose(self,measured):
        from .position_probe import parked_pose_check
        return parked_pose_check(measured,wrist_yaw_tolerance_deg=10. if self.stage in ('clearance','load-hold','reference-dose','soft-hold','official-basic','official-free') else 2.)

    def authorize_official_frame(self, target, feedforward, kp, kd):
        """Authorize one complete official-basic native MIT frame.

        The dedicated runner owns timing and state transitions.  This scope
        independently binds the exact seven-joint target and all six arm
        gains/feedforwards before the native sender may emit any CAN packet.
        """
        if self.stage not in ('official-basic','official-free') or self.pending is not None or self.current is not None:
            raise CommandRejected('Official-basic frame outside its dedicated scope')
        from .dual_control import vector
        q=vector(target);ff=np.asarray(feedforward,dtype=float);kp=np.asarray(kp,dtype=float);kd=np.asarray(kd,dtype=float)
        if any(x.shape!=(6,) or not np.isfinite(x).all() for x in (ff,kp,kd)):
            raise CommandRejected('Official-basic requires six finite gains/feedforwards')
        limits=np.asarray([self.robot.config.joint_limits[j] for j in JOINTS],dtype=float)
        if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
            raise CommandRejected('Official-basic target outside registered limits')
        from .official_basic import OFFICIAL_KP, OFFICIAL_KD
        if getattr(self.robot,'_support_measurement_only',False):
            if np.any(ff!=0) or not np.allclose(kp,KP,rtol=0,atol=1e-9) or not np.allclose(kd,KD,rtol=0,atol=1e-9):
                raise CommandRejected('Support scope requires native position gains and zero feedforward')
        if (np.any(kp<OFFICIAL_KP-1e-9) or np.any(kp>np.asarray(KP)+1e-9)
                or np.any(kd<OFFICIAL_KD-1e-9) or np.any(kd>np.asarray(KD)+1e-9)
                or np.any(np.abs(ff)>self.ff_caps+1e-9)):
            raise CommandRejected('Official-basic gains/feedforward outside fixed envelope')
        self.pending=(q.copy(),ff.copy(),kp.copy(),kd.copy())

    def prepare_frame(self, elapsed, measured):
        if self.pending is not None or self.current is not None:
            raise CommandRejected('Previous compensation frame is still pending')
        if self.stage=='soft-hold':
            model=np.asarray(self.gravity(measured),dtype=float)
            if model.shape!=(6,) or not np.isfinite(model).all() or np.any(np.abs(model)>[1.5,8.5,8.5,3.,1.5,1.5]):
                raise CommandRejected('Soft-hold model hypothesis outside audited bounds')
            q,ff,phase,fraction,model,kp,kd=self.soft_state.frame(elapsed,measured,model)
            self.pending=(q.copy(),ff.copy(),kp.copy(),kd.copy())
            return q,ff,phase,fraction,model
        target,axis,fraction,phase=recipe(elapsed,self.stage)
        gravity=np.asarray(self.gravity(measured),dtype=float)
        if gravity.shape!=(6,) or not np.isfinite(gravity).all() or np.any(np.abs(gravity)>[1.5,8.5,8.5,3.,1.5,1.5]):
            raise CommandRejected('Native model prediction exceeds the audited candidate range')
        ff=np.zeros(6)
        if axis == 'all':ff=fraction*gravity
        elif axis is not None:ff[axis]=fraction*gravity[axis]
        if self.stage!='reference-dose' and np.any(np.abs(ff)>self.ff_caps):
            raise CommandRejected('Compensation feedforward exceeds the fixed test dose')
        if self.stage=='reference-dose':
            ff=self.dose_state.feedforward(gravity,axis,fraction)
        self.pending=(target.copy(),ff.copy())
        return target,ff,phase,fraction,gravity

    def validate_target(self,q):
        if self.pending is None or not np.allclose(q,self.pending[0],rtol=0,atol=1e-10):
            raise CommandRejected('Compensation command differs from the fixed probe recipe')
        if self.stage in ('official-basic','official-free'):
            return
        if self.stage in ('load-hold','reference-dose','soft-hold'):
            from .load_hold import validate_target
            validate_target(q)
            return
        if self.stage=='clearance':
            from .clearance_probe import validate_target
            validate_target(q)
            return
        if self.stage in ('sweep','baseline'):
            from .compensation_sweep import validate_target
            validate_target(q)
            return
        if (np.any(q<0) or np.any(q>ANCHOR) or abs(q[2]-q[1])>1e-10):
            raise CommandRejected('Compensation pose exceeds the low-clearance envelope')

    def expected_torque(self,index):
        if self.pending is None:
            raise CommandRejected('Compensation torque has no authorized frame')
        return float(self.pending[1][index])

    def validate_prepared(self,physical,kp,kd,gravity,gripper):
        self.validate_target(physical)
        expected_kp,expected_kd=(self.pending[2:4] if self.stage in ('soft-hold','official-basic','official-free') else (KP,KD))
        if (not np.allclose(kp,expected_kp,rtol=0,atol=1e-9) or not np.allclose(kd,expected_kd,rtol=0,atol=1e-9) or
                not np.allclose(gravity,self.pending[1],rtol=0,atol=1e-10)
                or not math.isfinite(gripper) or abs(gripper)>3.5):
            raise CommandRejected('Compensation parameters differ from the complete authorized frame')

    def motor_command(self,motor_name,method,args,kwargs):
        if self.stage not in ('soft-hold','official-basic','official-free') or motor_name=='gripper':return super().motor_command(motor_name,method,args,kwargs)
        if self.current is None or self.pending is None or method!='send_mit' or kwargs or len(args)!=5 or motor_name not in JOINTS:
            raise CommandRejected('Soft-hold raw send outside complete authorized action')
        i=JOINTS.index(motor_name);p,v,kp,kd,tau=np.asarray(args,dtype=float)
        if (not np.isfinite([p,v,kp,kd,tau]).all() or abs(p-math.radians(self.current[i]))>1e-9
                or v!=0 or abs(kp-self.pending[2][i])>1e-9 or abs(kd-self.pending[3][i])>1e-9
                or abs(tau-self.pending[1][i])>1e-9):
            raise CommandRejected('Soft-hold packet changed checked target/gain/feedforward')

    @contextmanager
    def command(self,action):
        try:
            with super().command(action):yield
        finally:
            self.pending=None


class NativeWireAudit:
    """Passive SocketCAN observer; never transmits or owns a motor handle."""
    def __init__(self,interface,*,caps=FF_CAPS,driver_limits=False):
        import can
        self.caps=np.asarray(caps,dtype=float)
        if driver_limits:
            from .driver_limits import load
            ceiling=np.asarray([load()['firmware_limit_torque_nm'][j] for j in JOINTS[:6]])
        else:
            ceiling=np.asarray([2.,9.,9.,3.5,2.,2.])
        if self.caps.shape!=(6,) or not np.isfinite(self.caps).all() or np.any(self.caps<0) or np.any(self.caps>ceiling):
            raise CommandRejected('Invalid passive wire audit caps')
        self.bus=can.Bus(channel=interface,interface='socketcan',receive_own_messages=False)
        self.seen=set()
        self.last={}
        self.peak_ff={}

    @staticmethod
    def decode(aid,data):
        mid=aid&255
        if (aid>>24)&31!=1 or not 1<=mid<=7 or len(data)!=8:return None
        large=mid<=3
        return dict(motor_id=mid,kp=int.from_bytes(data[4:6],'big')/65535*(5000. if large else 500.),
            kd=int.from_bytes(data[6:8],'big')/65535*(100. if large else 5.),
            ff_nm=((aid>>8)&65535)/65535*(72. if large else 28.)-(36. if large else 14.))

    def check(self):
        for _ in range(128):
            msg=self.bus.recv(timeout=0)
            if msg is None:break
            if msg.is_error_frame:raise CommandRejected('CAN error during passive native packet audit')
            if not msg.is_extended_id or msg.is_remote_frame:continue
            d=self.decode(msg.arbitration_id,bytes(msg.data))
            if d is None:continue
            i=d['motor_id']-1;kp=KP[i] if i<6 else 0.;kd=KD[i] if i<6 else 1.5
            if abs(d['kp']-kp)>.09 or abs(d['kd']-kd)>.003:
                raise CommandRejected('Native MIT packet gain encoding differs from the manufacturer protocol: '+str(d))
            cap=self.caps[i] if i<6 else 3.5
            if abs(d['ff_nm'])>cap+.002:
                raise CommandRejected('Native MIT packet feedforward exceeds the test cap: '+str(d))
            self.seen.add(i+1);self.last[str(i+1)]=d
            self.peak_ff[str(i+1)]=max(self.peak_ff.get(str(i+1),0.),abs(d['ff_nm']))

    def close(self):self.bus.shutdown()


def holding_error_check(rows,phase,q,target,elapsed,bad_since,stage='low'):
    if stage=='sweep':
        from .compensation_sweep import error_check
        return error_check(rows,phase,q,target,elapsed,bad_since)
    if phase.startswith('shoulder_'):
        axis=1;baseline=[r['physical_deg'][axis] for r in rows if 8.<=r['elapsed_s']<10.]
    elif phase.startswith('elbow_'):
        axis=2;baseline=[r['physical_deg'][axis] for r in rows if 26.<=r['elapsed_s']<28.]
    else:return None
    if len(baseline)<10:raise CommandRejected('No steady baseline before compensation')
    before=abs(target[axis]-float(np.mean(baseline)))
    worse=abs(target[axis]-q[axis])>before+.12
    if not worse:return None
    bad_since=elapsed if bad_since is None else bad_since
    if elapsed-bad_since>=.4:
        raise CommandRejected('Compensation increased the holding error; reject this model/frame hypothesis')
    return bad_since


def run_compensation(robot,emit,stop):
    if robot._compensation_probe.stage=='soft-hold':
        from .soft_hold import run
        return run(robot,emit,stop)
    from .native_manual import NativeManualSender
    from .manual_control import thermal_pretrip
    from .native_homing import homing_deadline
    sender=NativeManualSender(robot);scope=robot._compensation_probe
    wire=NativeWireAudit(robot.config.port,caps=scope.ff_caps)
    rows=[];history=deque();previous=None;bad_since=None;start=time.monotonic();checked=set()
    applied_target=np.zeros(7)  # verified startup home; feedback precedes the next target send
    emit('compensation_probe_started',plan=plan_summary(execute=True,stage=scope.stage),gravity_reference_verified=False)
    try:
        while True:
            if stop.is_set():raise CommandRejected('Compensation probe stopped by operator/peer')
            elapsed=time.monotonic()-start
            if elapsed>scope.duration:break
            with homing_deadline(.4):
                q,health=robot.sft_home.feedback().refresh_disabled()
                if health.get('temperature_max') is not None:thermal_pretrip(float(health['temperature_max']),'compensation_probe')
                target,_,_,phase=recipe(elapsed,scope.stage)
                emit('compensation_probe_observation',elapsed_s=elapsed,phase=phase,
                     physical_deg=np.asarray(q,dtype=float).tolist(),target_physical_deg=target.tolist(),health=health)
                from .clearance_probe import CLEARANCE_TRACKING_ERROR_DEG
                tracking_limits=CLEARANCE_TRACKING_ERROR_DEG if scope.stage=='clearance' else TRACKING_ERROR_DEG
                if scope.stage in ('load-hold','reference-dose'):
                    from .load_hold import TRACKING_DEG
                    tracking_limits=TRACKING_DEG
                q=sample_check(q,target,previous,tracking_error_deg=tracking_limits)
                history.append((elapsed,q.copy()))
                while len(history)>1 and elapsed-history[0][0]>.2:history.popleft()
                dt=elapsed-history[0][0]
                velocity=(q-history[0][1])/dt if dt>=.05 else np.zeros(7)
                speed_limits=np.full(6,2.)
                if scope.stage=='clearance':
                    from .clearance_probe import CLEARANCE_SPEED_DEG_S
                    speed_limits=np.asarray(CLEARANCE_SPEED_DEG_S)
                if scope.stage in ('load-hold','reference-dose'):
                    from .load_hold import SPEED_DEG_S
                    speed_limits=np.asarray(SPEED_DEG_S)
                if np.any(np.abs(velocity[:6])>speed_limits) or abs(velocity[6])>20.:
                    emit('compensation_probe_speed_rejected',elapsed_s=elapsed,
                         velocity_deg_s=velocity.tolist(),limits_deg_s=[*speed_limits.tolist(),20.])
                    raise CommandRejected('Compensation probe joint-speed limit exceeded')
                if scope.stage=='sweep':
                    from .compensation_sweep import progress_check
                    progress_check(rows,elapsed,checked)
                wire.check()
                if elapsed>=2. and wire.seen!=set(range(1,8)):
                    raise CommandRejected('Native gain encoding not independently observed before compensation')
                bad_since=holding_error_check(rows,phase,q,target,elapsed,bad_since,scope.stage)
                if scope.stage=='reference-dose':
                    scope.dose_state.observe(rows,elapsed,q)
                    if scope.dose_state.baseline is not None and not scope.dose_baseline_emitted:
                        emit('reference_dose_baseline',**scope.dose_state.baseline)
                        scope.dose_baseline_emitted=True
                target,ff,phase,fraction,model_tau=scope.prepare_frame(elapsed,q)
                sender.prepare(target,kp=KP,kd=KD,gravity=ff,
                    gripper_kp=robot.config.gripper_mit_kp,gripper_kd=robot.config.gripper_mit_kd,
                    gripper_feedforward_limit=robot.config.gripper_mit_torque_limit)
                sender.send()
                state=[robot.motors[j].get_state() for j in JOINTS]
                torques=[float(s.torq) for s in state]
                if not np.isfinite(torques).all():raise CommandRejected('Nonfinite native torque telemetry')
            record=dict(elapsed_s=elapsed,phase=phase,fraction=fraction,physical_deg=q.tolist(),
                target_physical_deg=target.tolist(),native_gravity_prediction_nm=model_tau.tolist(),
                feedforward_nm=ff.tolist(),estimated_pd_hold_nm=pd_position_effort(applied_target,q).tolist(),
                pd_target_physical_deg=applied_target.tolist(),position_kp=list(KP),position_kd=list(KD),
                feedback_age_s=[health['feedback_age_max']]*6,
                diagnostic_encoder_velocity_deg_s=velocity.tolist(),native_reported_torque_nm=torques,health=health)
            rows.append(record);emit('compensation_probe_sample',**record)
            previous=q.copy();applied_target=target.copy();time.sleep(.05)
        if len(rows)<400:raise CommandRejected('Insufficient compensation samples')
        emit('compensation_probe_complete',samples=len(rows),wire_gains_verified=sorted(wire.seen),
             last_wire_commands=wire.last,wire_peak_feedforward_nm=wire.peak_ff)
    except BaseException as exc:
        emit('compensation_probe_rejected',error=f'{type(exc).__name__}: {exc}',
             wire_gains_verified=sorted(wire.seen),wire_peak_feedforward_nm=wire.peak_ff)
        raise
    finally:
        sender.reset();scope.pending=None;wire.close()


def compensation_owner(spec,emit,stop):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .registered_arm import registration
    from .lifecycle import make_follower
    from .position_probe import run_probe
    arm=registration(spec.role)
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],
        can_adapter='socketcan',calibration_dir=arm['calibration'].parent,cameras={})
    robot=make_follower(cfg,emit,lock_owned=True,registered_role=spec.role,stop_event=stop,
        operation='compensation_probe' if spec.role=='leader' else 'position_probe',
        startup_reason='compensation_probe_startup',
        compensation_stage=spec.options.get('compensation_stage','low') if spec.role=='leader' else 'low',
        compensation_baseline=spec.options.get('baseline') if spec.role=='leader' else None)
    connect=robot.connect
    def connect_then_probe():
        connect()
        if spec.role=='leader':run_compensation(robot,emit,stop)
        else:
            from .compensation_sweep import DURATION_S as sweep_duration, BASELINE_DURATION_S
            stage=spec.options.get('compensation_stage')
            duration=sweep_duration if stage=='sweep' else BASELINE_DURATION_S if stage=='baseline' else DURATION_S
            if stage=='soft-hold':
                from .soft_hold import DURATION_S as duration
            if stage=='reference-dose':
                from .reference_dose import DURATION_S as duration
            if stage=='load-hold':
                from .load_hold import DURATION_S as duration
            if stage=='clearance':
                from .clearance_probe import DURATION_S as duration
            run_probe(robot,'follower',emit,stop,duration_s=duration)
    robot.connect=connect_then_probe
    return robot


def effect_result(samples):
    result={}
    for axis,name,before_window,after_window in (
            (1,'shoulder_lift',(8.,10.),(20.,22.)),
            (2,'elbow_flex',(26.,28.),(38.,40.))):
        before=[r for r in samples if before_window[0]<=r['elapsed_s']<before_window[1]]
        after=[r for r in samples if after_window[0]<=r['elapsed_s']<after_window[1]]
        if len(before)<10 or len(after)<10:
            result[name]=dict(passed=False,reason='Missing steady A/B samples');continue
        b=float(np.mean([r['physical_deg'][axis] for r in before]))
        a=float(np.mean([r['physical_deg'][axis] for r in after]))
        eb,ea=abs(ANCHOR[axis]-b),abs(ANCHOR[axis]-a)
        spread=float(np.ptp([r['physical_deg'][axis] for r in after]))
        result[name]=dict(passed=bool(eb-ea>=.03 and spread<=.15),
            baseline_error_deg=eb,compensated_error_deg=ea,error_reduction_deg=eb-ea,
            estimated_pd_effort_reduction_nm=float(KP[axis]*math.radians(eb-ea)),
            plateau_peak_to_peak_deg=spread,
            mean_feedforward_nm=float(np.mean([r['feedforward_nm'][axis] for r in after])))
    return result


def pd_position_effort(applied_target, measured):
    """Use the target active during feedback, not the newly scheduled target."""
    from .dual_control import vector
    return np.asarray(KP)*np.deg2rad(vector(applied_target)[:6]-vector(measured)[:6])


def execute_compensation(output_dir, *, stage='low', baseline=None):
    from .access import require_hardware_available
    from .maintenance import preflight
    from .dual_session import ArmOwner,DualArmSession
    from .registered_arm import registration
    if stage not in ('low','sweep','baseline','clearance','load-hold','reference-dose','soft-hold'):raise CommandRejected('Unknown compensation stage')
    baseline_evidence=None
    if stage=='sweep':
        from .compensation_sweep import validate_baseline
        baseline_evidence=validate_baseline(baseline)
    if stage=='sweep':
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
        from .gravity_reference import load_gravity_reference
        model = SeeedB601RSFollowerConfig(port=registration('leader')['interface'], cameras={}).gravity_urdf_path
        load_gravity_reference('leader', model)  # before preflight, owner construction or startup home
    require_hardware_available('compensation_probe')
    require_hardware_available('position_probe')
    output_dir.mkdir(parents=True,exist_ok=False)
    try:
        before=preflight();(output_dir/'preflight.json').write_text(json.dumps(before,indent=2)+'\n')
        from .position_probe import parked_pose_check
        preflight_pose(before,check_pose=lambda q:parked_pose_check(q,wrist_yaw_tolerance_deg=10. if stage in ('clearance','load-hold','reference-dose','soft-hold') else 2.))
        if stage=='reference-dose':
            from .reference_dose import require_shared_temperature
            require_shared_temperature(before)
    except BaseException as exc:
        (output_dir/'summary.json').write_text(json.dumps(dict(passed=False,stage='preflight',
            motor_enable_sent=False,error=f'{type(exc).__name__}: {exc}'),indent=2)+'\n');raise
    owners=[ArmOwner(r,registration(r)['interface'],compensation_owner,
                    options=dict(compensation_stage=stage,baseline=str(baseline) if baseline is not None else None),
                    runtime_factory=None,factory_receives_stop=True) for r in ('follower','leader')]
    pair=DualArmSession(owners,output_dir=output_dir/'owners',timeout_s=360. if stage in ('reference-dose','soft-hold') else 240. if stage=='load-hold' else 180.);error=None
    try:
        with pair:pass
    except BaseException as exc:error=f'{type(exc).__name__}: {exc}'
    post_error=None
    try:after=preflight()
    except BaseException as exc:after={};post_error=f'{type(exc).__name__}: {exc}'
    (output_dir/'postflight.json').write_text(json.dumps(after,indent=2)+'\n')
    roles={};effects={}
    for role,prefix in (('follower','position_probe'),('leader','compensation_probe')):
        f=output_dir/'owners'/(role+'.jsonl')
        rows=[json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        events=[r['event'] for r in rows]
        order=['compensation_probe_startup_home_complete',prefix+'_complete',
               'shutdown_home_complete','disable_started','disconnected','owner_closed']
        ordered=all(events.count(e)==1 for e in order) and [events.index(e) for e in order]==sorted(events.index(e) for e in order)
        samples=[r for r in rows if r['event']==prefix+'_sample']
        closed=bool(rows) and rows[-1]['event']=='owner_closed' and rows[-1].get('ok') is True
        roles[role]=dict(completed=ordered and closed,samples=len(samples),
            home_before_disable=any(r['event']=='disable_started' and r.get('zero_verified') is True for r in rows),
            owner_closed_ok=closed)
        if role=='leader':
            if stage=='soft-hold':
                from .soft_hold import effect_result as soft_result
                effects=soft_result(samples)
            elif stage=='reference-dose':
                from .reference_dose import effect_result as dose_result
                effects=dose_result(samples)
            elif stage=='load-hold':
                from .load_hold import effect_result as held_result
                effects=held_result(samples)
            elif stage=='clearance':
                from .clearance_probe import effect_result as clearance_result
                effects=clearance_result(samples)
            elif stage=='baseline':
                from .compensation_sweep import baseline_result
                effects=baseline_result(samples)
            elif stage=='sweep':
                from .compensation_sweep import effect_result as sweep_result
                effects=sweep_result(samples)
            else:effects=effect_result(samples)
    disabled=len(after)==2 and all(not h['blockers'] and all(v['mode']==0 and v['flags']==0
        for v in h['samples'][-1].values()) for h in after.values())
    report=dict(test=('qualified static low-stiffness hold; NO human drag' if stage=='soft-hold' else 'native-position local bounded 5/10/25/50-percent feedforward dose' if stage=='reference-dose' else 'native PD-only operator-demonstrated position hold; no gravity feedforward' if stage=='load-hold' else 'native PD-only sequential clearance; no gravity feedforward' if stage=='clearance' else 'native PD-only three-axis paired baseline; no gravity feedforward' if stage=='baseline'
                      else 'native gravity 5/10-percent A/B at unchanged position gains' if stage=='low'
                      else 'native full-compensation paired sweeps at unchanged position gains'),
        plan=plan_summary(execute=True,stage=stage),baseline_evidence=baseline_evidence,error=error,owner_errors=pair.errors,roles=roles,effects=effects,
        postflight_error=post_error,final_all_disabled=disabled,output_directory=str(output_dir),
        full_gravity_compensation_accepted=False,gravity_reference_verified=False,free_drag_accepted=False)
    report['passed']=error is None and not pair.errors and disabled and all(r['completed'] for r in roles.values()) and bool(effects) and all(r['passed'] for r in effects.values())
    report['full_gravity_compensation_accepted']=stage=='sweep' and report['passed']
    report['measurement_completed']=error is None and not pair.errors and disabled and all(r['completed'] for r in roles.values())
    report['clearance_verified']=False
    report['acceptance_scope']=('Static low-stiffness pose retention only; no hand-drag/contact/full-gravity approval' if stage=='soft-hold' else 'Local incremental feedforward response with unchanged native position gains; no gravity-frame/manual approval' if stage=='reference-dose' else 'Motor-angle arrival and stationarity only; contact clearance not inferred; no gravity/manual approval' if stage=='load-hold' else 'Position response only; onsite clearance confirmation required; no compensation approval' if stage=='clearance' else 'PD-only baseline/model comparison; no compensation approval' if stage=='baseline' else
        'Position-held low-pose paired sweeps and combined full compensation; no free-drag approval')
    (output_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
