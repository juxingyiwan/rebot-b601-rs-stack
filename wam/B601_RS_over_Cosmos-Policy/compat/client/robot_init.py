"""LIBERO-Plus-style joint-space initial-state perturbation around calibrated zero.

Adaptation to B601: six physical arm joints, closed gripper, and rejection of
directions outside native joint limits. No calibration reads/writes or new zeros.
"""
import logging
import math
import time
from contextlib import contextmanager
import numpy as np
from wire import JOINTS

CONTROL_HZ=30
MAX_TICK_S=2.0
MAX_MOTION_S=60.

DEFAULTS=dict(robot_init=False,robot_init_radius_rad=0.,robot_init_seed=42,robot_init_variant=1,
    robot_init_speed_deg_s=5.,robot_init_accel_deg_s2=20.,
    robot_init_hold_seconds=.5,robot_init_target_tolerance_deg=1.5,robot_init_settle_timeout_s=10.)


def validate_options(options):
    values={k:options.get(k,v) for k,v in DEFAULTS.items()}
    if type(values['robot_init']) is not bool:raise ValueError('robot_init must be true or false')
    for key in ('robot_init_seed','robot_init_variant'):
        if type(values[key]) is not int:raise ValueError(key+' must be an integer')
    if not 0<=values['robot_init_seed']<2**32:raise ValueError('Robot Init seed must be within [0,2**32)')
    if not 1<=values['robot_init_variant']<=100:raise ValueError('Robot Init variant must be 1..100')
    radius=values['robot_init_radius_rad']
    if type(radius) not in (int,float) or not math.isfinite(radius) or not 0<=radius<=2.0:
        raise ValueError('robot_init_radius_rad must be finite and within [0, 2.0]')
    # Radius is authoritative; retain the old boolean argument for CLI compatibility.
    values['robot_init']=radius>0
    if values['robot_init'] and not options.get('startup_home',True):
        raise ValueError('Robot Init requires startup_home=true')
    bounds={'robot_init_speed_deg_s':180.,'robot_init_accel_deg_s2':360.,
            'robot_init_target_tolerance_deg':10.,'robot_init_hold_seconds':30.,
            'robot_init_settle_timeout_s':120.}
    for key,upper in bounds.items():
        value=values[key]
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<=upper:
            raise ValueError(key+f' must be finite within (0, {upper}]')
    hold=values['robot_init_hold_seconds']
    if hold>=values['robot_init_settle_timeout_s']:
        raise ValueError('Robot Init hold must be shorter than settle timeout')
    return values


def add_arguments(parser, *, short_aliases=False):
    from runtime_config import parse_bool
    # Short names belong to the task launcher; other callers keep their own CLI.
    aliases={'robot_init_radius_rad':'--rad', 'robot_init_seed':'--seed',
             'robot_init_variant':'--variant',
             'robot_init_target_tolerance_deg':'--tolerance-deg',
             'robot_init_hold_seconds':'--hold-seconds'} if short_aliases else {}
    help_text={
        'robot_init_radius_rad':'Robot Init six-joint L2 radius in radians, 0..2.0 (0 disables)',
        'robot_init_seed':'Robot Init seed only; integer 0..4294967295',
        'robot_init_variant':'Robot Init accepted target index, 1..100',
        'robot_init_target_tolerance_deg':'Robot Init per-joint arrival tolerance in degrees, (0,10]',
        'robot_init_hold_seconds':'Robot Init continuous arrival hold in seconds, (0,30] and below settle timeout'}
    for key,default in DEFAULTS.items():
        flags=['--'+key.replace('_','-')]
        if key in aliases:flags.append(aliases[key])
        parser.add_argument(*flags,dest=key,type=parse_bool if key=='robot_init' else type(default),
                            default=default,help=help_text.get(key))
    # Accept the old stability aliases; hold-seconds controls the measured hold.
    import argparse
    for key in ('stable-seconds','stable-range-deg'):
        parser.add_argument('--robot-init-'+key,type=float,help=argparse.SUPPRESS)


def sample_plan(config,options):
    values=validate_options(options)
    limits=np.asarray([config.joint_limits[j] for j in JOINTS],dtype=float)
    directions=np.asarray([config.joint_directions[j] for j in JOINTS],dtype=float)
    if limits.shape!=(7,2) or not np.isfinite(limits).all() or np.any(limits[:,0]>0) or np.any(limits[:,1]<0):
        raise ValueError('Native limits must contain the existing motor zero')
    if not np.isfinite(directions).all() or np.any(directions==0):raise ValueError('Invalid native joint directions')
    rng=np.random.RandomState(values['robot_init_seed']);accepted=0
    for attempt in range(1,100001):
        vector=rng.randn(6);norm=np.linalg.norm(vector)
        if norm==0:continue
        target=np.r_[np.rad2deg(vector/norm*values['robot_init_radius_rad']),0.]
        if np.any(target<limits[:,0]) or np.any(target>limits[:,1]):continue
        accepted+=1
        if accepted==values['robot_init_variant']:break
    else:raise ValueError('Cannot sample the requested Robot Init radius within native limits')
    return dict(**values,method='normalized_gaussian_joint_direction_with_native_limit_rejection',
        baseline_physical_deg=[0.]*7,target_physical_deg=target.tolist(),joint_names=list(JOINTS),
        arm_l2_radius_rad=float(np.linalg.norm(np.deg2rad(target[:6]))),
        rejected_samples=attempt-accepted,calibration_written=False,
        native_limits_deg=limits.tolist(),native_joint_directions=directions.tolist())


@contextmanager
def bounded_init(seconds):
    """Reuse Cosmos' main-thread timer; release it before ordinary exit homing."""
    from native_homing import HomingTimeout, homing_deadline
    try:
        with homing_deadline(seconds):yield
    except HomingTimeout as exc:
        raise RuntimeError('Robot Init exceeded its bounded initialization deadline') from exc


def check_tick_budget(started,stage):
    elapsed=time.monotonic()-started
    if elapsed>MAX_TICK_S:
        logging.getLogger(__name__).warning('Robot Init %s exceeded %.2fs (%.3fs); continuing', stage, MAX_TICK_S, elapsed)


def confirm_ready_pose(plan,state,result,event,frame):
    """The episode owns camera acquisition; recheck its fresh-feedback handoff."""
    target=np.asarray(plan['target_physical_deg'],dtype=float)
    state=np.asarray(state,dtype=float)
    if state.shape!=(7,) or not np.isfinite(state).all():
        raise RuntimeError('Invalid Robot Init policy-ready motor feedback')
    error=np.abs(state[:6]-target[:6]);worst=int(np.argmax(error))
    result.update(policy_ready_physical_deg=state.tolist(),arm_target_error_deg=error.tolist(),
                  max_arm_target_error_deg=float(error[worst]),worst_joint=JOINTS[worst],
                  actual_arm_l2_radius_rad=float(np.linalg.norm(np.deg2rad(state[:6]))))
    if np.max(error)>plan['robot_init_target_tolerance_deg']:
        raise RuntimeError('Robot Init pose drifted while waiting for fresh images: '
                           f'{JOINTS[worst]} error={error[worst]:.3f} deg')
    result.update(policy_ready=True,status='ready',policy_ready_monotonic=time.monotonic(),
                  policy_ready_camera=dict(frame))
    event('robot_init_ready',actual_physical=state.tolist(),arm_target_error_deg=error.tolist(),
          camera=dict(frame))
    return state.copy()


def move_after_home(robot,monitor,event,result,plan,*,publish=None,check_interrupt=None):
    """Reach and hold the measured perturbation pose before recording or policy control."""
    values=validate_options(plan);target=np.asarray(plan['target_physical_deg'],dtype=float)
    expected=sample_plan(robot.config,values)
    if not np.array_equal(target,np.asarray(expected['target_physical_deg'])):
        raise ValueError('Robot Init plan/config changed before execution')
    limits=np.asarray(expected['native_limits_deg']);directions=np.asarray(expected['native_joint_directions'])
    result.update(plan,requested=True,ok=False,policy_ready=False,status='moving',errors=[])
    started=time.monotonic()
    def read():
        if check_interrupt:check_interrupt()
        tick=time.monotonic()
        state,status=monitor.refresh_disabled()
        check_tick_budget(tick,'feedback')
        state=np.asarray(state,dtype=float)
        if state.shape!=(7,) or not np.isfinite(state).all():raise RuntimeError('Invalid Robot Init motor feedback')
        return state,status
    try:
        with bounded_init(5.):measured,_=read()
        if np.max(np.abs(measured[:6]))>5. or abs(measured[6])>3.:
            raise RuntimeError('Robot Init requires measured arrival at calibrated zero')
        start=np.clip(measured,*limits.T);start[6]=0.
        result.update(start_measured_physical_deg=measured.tolist(),start_command_physical_deg=start.tolist())
        delta=target-start;distance=float(np.max(np.abs(delta[:6])))
        duration=max(1/30,1.875*distance/values['robot_init_speed_deg_s'],
                     math.sqrt(5.774*distance/values['robot_init_accel_deg_s2']))
        if duration>MAX_MOTION_S:
            raise ValueError('Robot Init planned motion exceeds 60 seconds')
        frames=max(1,math.ceil(duration*CONTROL_HZ))
        result['planned_motion_s']=frames/CONTROL_HZ
        event('robot_init_started',**plan)
        def send(q):
            if check_interrupt:check_interrupt()
            tick=time.monotonic()
            if getattr(robot,'_emergency_disable_requested',False):raise RuntimeError('Robot Init aborted by native driver guard')
            feedback,status=monitor.snapshot()
            check_tick_budget(tick,'feedback before command')
            command={j+'.pos':float(v) for j,v in zip(JOINTS,q/directions)}
            sent=robot.send_action(command)
            if getattr(robot,'_emergency_disable_requested',False):raise RuntimeError('Robot Init aborted by native driver guard')
            actual=np.asarray([sent[j+'.pos'] for j in JOINTS],dtype=float)
            if not np.allclose(actual,q,atol=1e-5,rtol=0):raise RuntimeError('Native driver altered Robot Init target')
            event('robot_init_command',observed=np.asarray(feedback).tolist(),target_physical=q.tolist(),**status)
            if publish:publish(feedback,sent)
            check_tick_budget(tick,'command/publish')
            time.sleep(1/CONTROL_HZ)  # Never catch up with faster commands after a slow iteration.
        with bounded_init(frames/CONTROL_HZ+values['robot_init_settle_timeout_s']+5.):
            for i in range(1,frames+1):
                u=i/frames;alpha=10*u**3-15*u**4+6*u**5
                send(start+delta*alpha)
            # Check deadlines before accepting arrival, including after blocking I/O.
            result['status']='settling'
            deadline=time.monotonic()+values['robot_init_settle_timeout_s']
            within_since=None
            while True:
                if time.monotonic()>=deadline:raise RuntimeError('Robot Init did not reach/hold target before settle timeout')
                tick=time.monotonic();send(target)
                state,_=read();error=np.abs(state[:6]-target[:6]);now=time.monotonic()
                check_tick_budget(tick,'settle feedback/command')
                result.update(after_physical=state.tolist(),arm_target_error_deg=error.tolist())
                if now>=deadline:
                    raise RuntimeError('Robot Init did not reach/hold target: max error %.3f deg, tolerance %.3f deg; recording and policy not started' %
                                       (np.max(error),values['robot_init_target_tolerance_deg']))
                if np.max(error)<=values['robot_init_target_tolerance_deg']:
                    if within_since is None:within_since=now
                    if now-within_since>=values['robot_init_hold_seconds']:break
                else:within_since=None
        result.update(command_sequence_completed=True,arrival_check_enabled=True,
                      hold_seconds=values['robot_init_hold_seconds'],
                      completion_method='measured_target_tolerance_then_continuous_hold')
        result.update(ok=True,status='arrived',after_physical=state.tolist(),arm_target_error_deg=error.tolist(),
                      actual_arm_l2_radius_rad=float(np.linalg.norm(np.deg2rad(state[:6]))),completed_monotonic=time.monotonic())
        event('robot_init_completed',actual_physical=state.tolist(),target_physical=target.tolist(),arm_error_deg=error.tolist())
        print('[Robot Init] 扰动姿态已到位并保持；最大目标误差 %.3f°，实测扰动范数 %.5f rad' % (np.max(error),result['actual_arm_l2_radius_rad']),flush=True)
        print('[Robot Init] 目标电机角度 deg: '+str(np.round(target,3).tolist()),flush=True)
        print('[Robot Init] 实测电机角度 deg: '+str(np.round(state,3).tolist()),flush=True)
        return state.copy()
    except BaseException as exc:
        result.update(ok=False,status='aborted' if isinstance(exc,KeyboardInterrupt) else 'failed')
        result['errors'].append(type(exc).__name__+': '+str(exc));raise
    finally:result['elapsed_seconds']=time.monotonic()-started
