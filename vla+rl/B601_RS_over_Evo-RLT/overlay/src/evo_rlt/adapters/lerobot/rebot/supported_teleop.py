"""Externally weight-supported teleoperation using the existing native runtimes.

No gravity model, compensation fitting, alternate damping loop or recorder is
used. The normal manual profile stays suspended. The scope rejects nonzero
arm feedforward and checks the actual native MIT calls before transmission.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import select
import sys
import time

import numpy as np

from .access import PROJECT_ROOT
from .dual_control import B601ArmRuntime, DualRebotControl, vector
from .joints import JOINTS
from .leader import LeaderRuntime
from .lifecycle import CommandRejected
from .position_probe import PositionProbeScope, KP, KD, preflight_pose
from .native_homing import ARM_TOLERANCE_DEG
from .zero_servo import ZERO_PRECISION_DEG

PROFILE = 'configs/hardware/rebot_external_support_teleop.json'
MANUAL_KP = (15.,)*6
MANUAL_KD = (3.,5.,5.,3.,4.,4.)
POSE_HOLD = dict(enabled=True,quiet_speed_deg_s=.5,release_speed_deg_s=2.,settle_seconds=.3)
FOLLOWER_SPEED_DEG_S = 40.
MAX_SECONDS = 120.
PARKED_WRIST_YAW_DEG = 3.
HOLD_ERROR_TOLERANCE_DEG = 5.


def check_startup_pose(measured):
    """Admit an already parked arm using the original measured home tolerances.

    This check precedes enable; native measured hold and verified startup home
    still run before any teleoperation frame. Micro-motion probes stay stricter.
    """
    q = np.asarray(measured, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise CommandRejected('Invalid supported teleoperation startup feedback')
    parked_limits=np.full(6,ARM_TOLERANCE_DEG);parked_limits[4]=PARKED_WRIST_YAW_DEG
    if np.any(np.abs(q[:6]) > parked_limits) or abs(q[6]) > ZERO_PRECISION_DEG:
        raise CommandRejected('Supported teleoperation requires the original parked-home tolerance: '
            +f'measured_deg={q.tolist()}, parked_tolerance_deg={parked_limits.tolist()}, '
            +f'gripper_tolerance_deg={ZERO_PRECISION_DEG}')
    return q


def load_profile(root=PROJECT_ROOT):
    from .registered_arm import registration
    root=Path(root)
    data=json.loads((root/PROFILE).read_text())
    expected=dict(schema='evo-rlt.externally-supported-teleop.v1',
        gravity_feedforward=False,external_load_bearing_support_required=True,
        max_seconds=120,follower_speed_deg_s=FOLLOWER_SPEED_DEG_S,transition_seconds=2.,
        manual_kp=list(MANUAL_KP),manual_kd=list(MANUAL_KD),pose_hold=dict(POSE_HOLD),training_eligible=False,
        zero_reference_sha256=hashlib.sha256((root/'assets/calibration/dual_rebot/current_zero_20261119.json').read_bytes()).hexdigest(),
        calibration_sha256={r:registration(r,root=root)['calibration_sha256'] for r in ('follower','leader')},
        motor_identities={r:registration(r,root=root)['motor_identities'] for r in ('follower','leader')})
    if data!=expected:
        raise CommandRejected('External-support trial identity/parameters changed')
    return data


def plan(seconds=30.):
    if isinstance(seconds,bool) or not math.isfinite(seconds) or not 5<=seconds<=MAX_SECONDS:
        raise ValueError('Supported teleoperation duration must be 5..120 seconds')
    return dict(duration_s=float(seconds),external_load_bearing_support_required=True,
        parked_arm_tolerance_deg=[ARM_TOLERANCE_DEG]*4+[PARKED_WRIST_YAW_DEG,ARM_TOLERANCE_DEG],
        gravity_feedforward=False,master='native MIT measured entry hold / drag / quiet pose hold with 2s gain fade',
        manual_kp=list(MANUAL_KP),manual_kd=list(MANUAL_KD),pose_hold=dict(POSE_HOLD),
        follower='native position controller; existing common joint limits',
        follower_speed_deg_s=FOLLOWER_SPEED_DEG_S,half_degree_position_limit=False,
        stop='q/Esc/cancel/Ctrl+C: both original homes before disable; r/reset: both homes',
        gravity_compensation_accepted=False,free_drag_without_support_accepted=False)


def motion_result(samples):
    if len(samples)<20:return dict(verified=False,reason='Insufficient paired observations')
    leader=np.array([r['physical_deg']['leader'] for r in samples])
    follower=np.array([r['physical_deg']['follower'] for r in samples])
    a,b=np.ptp(leader,axis=0),np.ptp(follower,axis=0)
    axes=[]
    for i in range(7):
        if a[i]>=(2. if i==6 else .2) and b[i]>=(1. if i==6 else .1):
            correlation=float(np.corrcoef(leader[:,i],follower[:,i])[0,1])
            if math.isfinite(correlation) and correlation>=.5:
                axes.append(dict(joint=JOINTS[i],correlation=correlation))
    return dict(verified=bool(axes),leader_excursion_deg=a.tolist(),
                follower_excursion_deg=b.tolist(),observed_following_axes=axes)


def hold_result(samples):
    result={};seen_follow_motion=False;follow=[];qualified=[];last_motion_time=None
    for row in samples:
        if row.get('leader_pose_state')=='FOLLOW':
            follow.append(vector(row['physical_deg']['leader'])[:6])
            if len(follow)>1 and np.max(np.ptp(follow,axis=0))>=2.:
                seen_follow_motion=True;last_motion_time=row['elapsed_s']
        else:follow=[]
        qualified.append(seen_follow_motion)
    for name,source in [('entry','captured_on_entry'),('after_drag','captured_after_quiet')]:
        groups=[];current=[]
        for row,moved_before in zip(samples,qualified):
            if (name=='entry' or moved_before) and row.get('leader_pose_state')=='HOLD' and row.get('leader_target_source')==source and row.get('leader_hold_target_deg') is not None:
                current.append(row)
            elif current:groups.append(current);current=[]
        if current:groups.append(current)
        groups=[g for g in groups if len(g)>=10 and g[-1]['elapsed_s']-g[0]['elapsed_s']>=2.
                and (name=='entry' or (last_motion_time is not None and g[0]['elapsed_s']>last_motion_time))]
        if not groups:
            result[name]=dict(passed=False,reason='No continuous two-second hold after the latest meaningful motion');continue
        g=max(groups,key=len)
        error=np.array([vector(r['physical_deg']['leader'])-vector(r['leader_hold_target_deg']) for r in g])[:,:6]
        maximum=float(np.max(np.abs(error)))
        position=np.array([vector(r['physical_deg']['leader'])[:6] for r in g])
        targets=np.array([vector(r['leader_hold_target_deg'])[:6] for r in g])
        spread=float(np.max(np.ptp(position,axis=0)))
        target_spread=float(np.max(np.ptp(targets,axis=0)))
        result[name]=dict(passed=maximum<=HOLD_ERROR_TOLERANCE_DEG and spread<=.2 and target_spread<=1e-6,
            samples=len(g),duration_s=g[-1]['elapsed_s']-g[0]['elapsed_s'],
            max_abs_error_deg=maximum,tolerance_deg=HOLD_ERROR_TOLERANCE_DEG,peak_to_peak_motion_deg=spread,
            stationary_tolerance_deg=.2,target_peak_to_peak_deg=target_spread)
    result['observed_follow_motion']=seen_follow_motion
    result['passed']=all(result[k]['passed'] for k in ['entry','after_drag'])
    return result


class SupportedTeleopScope(PositionProbeScope):
    def __init__(self,robot,role):
        self.profile=load_profile()
        self.pending=None
        self.deadline=None
        super().__init__(robot,role)

    def check_startup_pose(self, measured):
        return check_startup_pose(measured)

    def bind(self,seconds):
        plan(seconds)
        if self.deadline is not None:raise CommandRejected('Trial scope already bound')
        self.deadline=time.monotonic()+float(seconds)+8. # warmup and native fade

    def _bounds(self,q):
        q=vector(q)
        limits=np.array([self.robot.config.joint_limits[j] for j in JOINTS])
        if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):
            raise CommandRejected('Supported teleoperation left registered physical limits')
        if self.deadline is None or time.monotonic()>self.deadline:
            raise CommandRejected('Supported teleoperation lifetime expired')
        return q

    def position(self,q):
        if self.current is not None:raise CommandRejected('Overlapping supported command')
        q=self._bounds(q)
        self.pending=dict(q=q.copy(),kp=np.array(KP),kd=np.array(KD),gripper=None)

    def validate_prepared(self,q,kp,kd,gravity,gripper):
        if self.role!='leader' or self.current is not None:
            raise CommandRejected('Only the supported leader may fade to damping')
        q=self._bounds(q);kp,kd,gravity=[np.asarray(a,dtype=float) for a in (kp,kd,gravity)]
        if any(a.shape!=(6,) for a in (kp,kd,gravity)):
            raise CommandRejected('Supported trial requires six complete native parameters')
        alpha=(KP[0]-kp[0])/(KP[0]-MANUAL_KP[0])
        if (not 0<=alpha<=1
                or not np.isfinite([*kp,*kd,*gravity,gripper]).all()
                or not np.allclose(kp,(1-alpha)*np.array(KP)+alpha*np.array(MANUAL_KP),rtol=0,atol=1e-9)
                or not np.allclose(kd,(1-alpha)*np.array(KD)+alpha*np.array(MANUAL_KD),rtol=0,atol=1e-9)
                or np.any(gravity!=0) or abs(gripper)>3.5-2.5*alpha+1e-9):
            raise CommandRejected('Supported trial requires native fade, bounded gripper and ZERO arm feedforward')
        self.pending=dict(q=q.copy(),kp=kp.copy(),kd=kd.copy(),gripper=float(gripper))

    def validate_target(self,q):
        self._bounds(q)
        if self.pending is None or not np.allclose(q,self.pending['q'],rtol=0,atol=1e-9):
            raise CommandRejected('Supported trial target was not completely prepared')

    @contextmanager
    def command(self,action):
        try:
            with super().command(action):yield
        finally:self.pending=None

    def motor_command(self,motor_name,method,args,kwargs):
        if self.current is None or self.pending is None or method!='send_mit' or kwargs or len(args)!=5 or motor_name not in JOINTS:
            raise CommandRejected('Raw motor send outside supported native action')
        p,v,kp,kd,tau=np.asarray(args,dtype=float)
        i=JOINTS.index(motor_name)
        if not np.isfinite([p,v,kp,kd,tau]).all():raise CommandRejected('Nonfinite native packet')
        if i==6:
            expected=self.pending['gripper']
            ok=p==v==kp==0 and kd==1.5 and abs(tau)<=3.5
            if expected is not None:ok=ok and abs(tau-expected)<1e-9
        else:
            ok=(abs(p-math.radians(self.current[i]))<1e-9 and v==0 and tau==0
                and kp==self.pending['kp'][i] and kd==self.pending['kd'][i])
        if not ok:raise CommandRejected('Supported native packet changed target/gains or enabled arm feedforward')


class SupportedFollowerRuntime(B601ArmRuntime):
    def _send(self,target,mode):
        if mode!='position':raise CommandRejected('Follower must remain in position mode')
        self.robot._supported_teleop.position(target)
        super()._send(target,mode)


class SupportedLeaderRuntime(LeaderRuntime):
    def _send(self,target,mode):
        if mode=='position':self.robot._supported_teleop.position(target)
        super()._send(target,mode)

    def snapshot(self):
        result=super().snapshot()
        return result


def owner_factory(spec,emit,stop):
    from .lifecycle import make_follower
    from .registered_arm import registration
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    arm=registration(spec.role)
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],
        calibration_dir=arm['calibration'].parent,cameras={})
    return make_follower(cfg,emit,registered_role=spec.role,lock_owned=True,stop_event=stop,
        operation='supported_teleop',startup_reason='supported_teleop_startup')


def runtime_factory(robot,spec):
    robot._supported_teleop.bind(spec.options['seconds'])
    if spec.role=='follower':return SupportedFollowerRuntime(robot,spec.role)
    # Reuse the existing native fade and damping. The zero vector explicitly
    # DISABLES model feedforward; it is not a fitted/approved gravity model.
    trial=dict(manual_kp=list(MANUAL_KP),damping=[*MANUAL_KD,1.5],pose_hold=dict(POSE_HOLD),feedforward_torque_caps_nm=[1.]*7)
    return SupportedLeaderRuntime(robot,'leader',trial=trial,gravity=lambda q:np.zeros(6))


@contextmanager
def terminal_keys(required):
    if not sys.stdin.isatty():
        if required:raise CommandRejected('Use a terminal for q/Esc/reset/Ctrl+C, or explicit bounded --noninteractive')
        yield lambda:''
        return
    import termios,tty,os
    fd=sys.stdin.fileno();before=termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield lambda:os.read(fd,32).decode('utf-8','ignore') if select.select([fd],[],[],0)[0] else ''
    finally:termios.tcsetattr(fd,termios.TCSADRAIN,before)


def execute(directory,*,seconds=30.,noninteractive=False):
    from .access import require_hardware_available
    from .dual_session import ArmOwner,DualArmSession
    from .maintenance import preflight
    from .registered_arm import registration
    plan(seconds);profile=load_profile();require_hardware_available('supported_teleop')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    report=dict(plan=plan(seconds),passed=False,gravity_compensation_accepted=False,
        support_free_teleoperation_accepted=False,training_eligible=False)
    pair=None;before=None;count=0;reason='duration';error=None;samples=[]
    events=directory/'control.jsonl'
    def emit(kind,**fields):
        with events.open('a') as f:f.write(json.dumps(dict(event=kind,time=time.time(),**fields))+'\n')
    try:
        with terminal_keys(not noninteractive) as keys:
            before=preflight();(directory/'preflight.json').write_text(json.dumps(before,indent=2)+'\n');preflight_pose(before,check_pose=check_startup_pose)
            owners=[ArmOwner(r,registration(r)['interface'],owner_factory,options=dict(seconds=float(seconds)),
                runtime_factory=runtime_factory,factory_receives_stop=True) for r in ('follower','leader')]
            pair=DualArmSession(owners,output_dir=directory/'owners')
            with pair:
                control=DualRebotControl(pair,max_speed_deg_s=profile['follower_speed_deg_s'],event=emit)
                def warmup():
                    end=time.monotonic()+.3
                    while time.monotonic()<end:control._snapshots();time.sleep(.02)
                    anchor=control._snapshots()
                    control.set_manual_control(True)
                    return anchor
                anchor=warmup()
                print('TELEOP_READY: external support must bear master weight; gravity OFF. q/Esc=home+exit; r=both home.',flush=True)
                emit('supported_teleop_ready',gravity_feedforward=False)
                start=time.monotonic()
                while time.monotonic()-start<float(seconds):
                    key=keys().lower()
                    if any(k in key for k in ('q','c','\x1b','\x03')) or (directory/'STOP').exists():
                        reason='operator_stop';break
                    if 'r' in key:
                        print('RESET: both arms homing; keep support and clear the motion path.',flush=True)
                        emit('supported_reset_requested');control.reset();anchor=warmup()
                        print('TELEOP_READY after both-arm reset',flush=True)
                    action=control.get_action();sent=control.send_manual_action(action)
                    snapshots=control._snapshots()
                    if noninteractive and any(np.any(np.abs(vector(snapshots[r]['physical'])-vector(anchor[r]['physical']))>
                                                        np.array([1.]*6+[2.])) for r in snapshots):
                        raise CommandRejected('Hands-off commissioning moved outside its 1-degree drift bound')
                    from .dual_control import action_to_physical
                    record=dict(elapsed_s=time.monotonic()-start,
                        physical_deg={r:s['physical'] for r,s in snapshots.items()},
                        follower_target_deg=action_to_physical(sent).tolist(),
                        leader_pose_state=snapshots['leader'].get('manual_pose_state'),
                        leader_target_source=snapshots['leader'].get('manual_target_source'),
                        leader_hold_target_deg=snapshots['leader'].get('last_manual_target_deg'))
                    samples.append(record);emit('supported_teleop_sample',**record);count+=1
                    time.sleep(.02)
                emit('supported_teleop_stopped',reason=reason,samples=count)
    except BaseException as exc:error=f'{type(exc).__name__}: {exc}'
    finally:
        if pair is not None:
            try:pair.close()
            except BaseException as exc:error=error or f'Cleanup: {exc}'
        try:
            after=preflight() if pair is not None else before or {}
            (directory/'postflight.json').write_text(json.dumps(after,indent=2)+'\n')
            disabled=len(after)==2 and all(not h['blockers'] and all(v['mode']==0 and v['flags']==0 for v in h['samples'][-1].values()) for h in after.values())
        except BaseException as exc:disabled=False;error=error or f'Postflight: {exc}'
        roles={}
        for role in ('follower','leader'):
            f=directory/'owners'/(role+'.jsonl');rows=[json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
            home=[i for i,r in enumerate(rows) if r['event']=='home_verified' and r.get('reason')=='shutdown']
            off=[i for i,r in enumerate(rows) if r['event']=='disable_started' and r.get('zero_verified')]
            roles[role]=dict(home_before_disable=len(home)==len(off)==1 and home[0]<off[0],
                owner_closed_ok=bool(rows) and rows[-1]['event']=='owner_closed' and rows[-1].get('ok') is True)
        report.update(samples=count,error=error,owner_errors=pair.errors if pair is not None else {},
            stop_reason=reason,roles=roles,final_all_disabled=disabled,output_directory=str(directory))
        report['loop_and_shutdown_passed']=error is None and count>=10 and disabled and not report['owner_errors'] and all(r['home_before_disable'] and r['owner_closed_ok'] for r in roles.values())
        report['motion']=motion_result(samples)
        report['pose_hold']=hold_result(samples)
        report['passed']=report['loop_and_shutdown_passed'] and report['motion']['verified'] and report['pose_hold']['passed']
        (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
