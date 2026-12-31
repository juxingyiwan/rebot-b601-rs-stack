"""Fixed, small position probe using the managed native follower driver.

This is an admission-limited commissioning operation, not a manual/policy
runtime. It never enables gravity feedforward or changes motor parameters.
"""
from contextlib import contextmanager
import json
import math
import threading
import time

import numpy as np

from .joints import JOINTS
from .lifecycle import CommandRejected

AMPLITUDE_DEG = .5
DURATION_S = 22.
TRACKING_ERROR_DEG = (2., 2., 2., 2., 2., 2.)
KP = (50., 150., 150., 50., 50., 50.)
KD = (3., 10., 10., 5., 4., 4.)
SCALE = (1., 1., -1., -1., -1., 1., 6.)


def recipe(elapsed, role):
    """Two separate 8s raised-cosine excursions; all other targets stay zero."""
    q = np.zeros(7)
    if role not in ('leader', 'follower') or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid position probe time/role')
    if role == 'leader':
        for axis, start in ((1, 3.), (2, 11.)):
            if start <= elapsed <= start+8.:
                q[axis] = AMPLITUDE_DEG*(1.-math.cos(2.*math.pi*(elapsed-start)/8.))/2.
    return q


class PositionProbeScope:
    """Validate targets AND the actual native MIT calls before motor I/O."""
    def __init__(self, robot, role):
        self.robot, self.role = robot, role
        self.owner = threading.get_ident()
        self.current = None
        self.validate_config()

    def validate_config(self):
        c = self.robot.config
        if (self.role not in ('leader', 'follower') or c.gravity_compensation is not False
                or tuple(c.joint_directions[j] for j in JOINTS) != SCALE
                or tuple(c.mit_kp[j] for j in JOINTS[:6]) != KP
                or tuple(c.mit_kd[j] for j in JOINTS[:6]) != KD
                or (c.gripper_mit_kp, c.gripper_mit_kd, c.gripper_mit_torque_limit) != (12., .05, 3.5)
                or c.cameras):
            raise CommandRejected('Position probe requires unchanged native position gains, no gravity and no cameras')

    def check_startup_pose(self, measured):
        return parked_pose_check(measured)

    @contextmanager
    def command(self, action):
        self.validate_config()
        if threading.get_ident() != self.owner or threading.current_thread() is not threading.main_thread():
            raise CommandRejected('Position probe requires the motor owner main thread')
        if self.current is not None or set(action) != {j+'.pos' for j in JOINTS}:
            raise CommandRejected('Position probe requires one complete, nonnested native action')
        try:
            q = np.asarray([action[j+'.pos']*s for j,s in zip(JOINTS, SCALE)], dtype=float)
        except (TypeError, ValueError) as exc:
            raise CommandRejected('Invalid position probe target') from exc
        if not np.isfinite(q).all():
            raise CommandRejected('Nonfinite position probe target')
        self.validate_target(q)
        self.current = q
        try:
            yield
        finally:
            self.current = None

    def validate_target(self, q):
        allowed = (1, 2) if self.role == 'leader' else ()
        if any((v < 0 or v > AMPLITUDE_DEG) if i in allowed else v != 0 for i,v in enumerate(q)):
            raise CommandRejected('Position probe target outside the fixed half-degree shoulder/elbow envelope')
        if sum(q[i] > 1e-12 for i in allowed) > 1:
            raise CommandRejected('Position probe moves only one joint at a time')

    def expected_torque(self, index):
        return 0.

    def motor_command(self, motor_name, method, args, kwargs):
        if self.current is None or method != 'send_mit' or kwargs or len(args) != 5 or motor_name not in JOINTS:
            raise CommandRejected('Position probe accepts only native MIT sends within a checked action')
        values = np.asarray(args, dtype=float)
        if not np.isfinite(values).all():
            raise CommandRejected('Nonfinite native probe command')
        pos, vel, kp, kd, tau = values
        i = JOINTS.index(motor_name)
        if i == 6:
            valid = pos == vel == kp == 0 and kd == 1.5 and abs(tau) <= 3.5
        else:
            valid = (abs(pos-math.radians(self.current[i])) < 1e-9 and vel == 0
                     and kp == KP[i] and kd == KD[i] and abs(tau-self.expected_torque(i)) < 1e-9)
        if not valid:
            raise CommandRejected('Position probe rejected altered gains, target or feedforward')


def parked_pose_check(measured, *, wrist_yaw_tolerance_deg=2.):
    """Disabled entry only, before measured enable-hold and verified native home.

    The clearance diagnostic admits wrist settling up to ten degrees while
    disabled. It never sends that error directly as a zero-position step.
    Active tracking and native home verification retain their own limits.
    """
    from .native_homing import ARM_TOLERANCE_DEG
    from .zero_servo import ZERO_PRECISION_DEG
    q = np.asarray(measured, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise CommandRejected('Invalid parked probe feedback')
    if wrist_yaw_tolerance_deg not in (2.,3.,10.):raise CommandRejected('Invalid parked wrist tolerance')
    limits=np.full(6,ARM_TOLERANCE_DEG);limits[4]=wrist_yaw_tolerance_deg
    if np.any(np.abs(q[:6]) > limits) or abs(q[6]) > ZERO_PRECISION_DEG:
        raise CommandRejected('Probe near-zero parked entry rejected: measured_deg='+str(q.tolist())
                              +', arm_tolerance_deg='+str(limits.tolist())
                              +', gripper_tolerance_deg='+str(ZERO_PRECISION_DEG))
    return q


from .zero_servo import ZERO_PRECISION_DEG


def sample_check(measured, target, previous=None, *, tracking_error_deg=TRACKING_ERROR_DEG):
    q, target = np.asarray(measured, dtype=float), np.asarray(target, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all() or target.shape != (7,) or not np.isfinite(target).all():
        raise CommandRejected('Invalid position probe feedback')
    tracking_limits = np.asarray(tracking_error_deg,dtype=float)
    if tracking_limits.shape!=(6,) or not np.isfinite(tracking_limits).all() or np.any(tracking_limits<=0) or np.any(tracking_limits>np.array([3.,3.,3.5,3.,3.,3.])):
        raise CommandRejected('Invalid bounded position-probe tracking limits')
    if np.any(np.abs(q[:6]-target[:6]) > tracking_limits) or abs(q[6]) > ZERO_PRECISION_DEG:
        raise CommandRejected('Position probe left the near-zero tracking envelope: '
            +f'measured_deg={q.tolist()}, target_deg={target.tolist()}, '
            +f'error_deg={(q-target).tolist()}, tracking_limits_deg={tracking_limits.tolist()}')
    if previous is not None and np.max(np.abs(q-np.asarray(previous))) > .5:
        raise CommandRejected('Position probe feedback changed too rapidly')
    return q


def run_probe(robot, role, emit, stop, *, clock=time.monotonic, sleep=time.sleep,
              deadline=None, duration_s=DURATION_S):
    from .native_homing import homing_deadline
    from .lifecycle import measured_hold_action
    from .manual_control import thermal_pretrip
    deadline = homing_deadline if deadline is None else deadline
    start = clock()
    previous = None
    count = 0
    emit('position_probe_started', role=role, amplitude_deg=AMPLITUDE_DEG,
         duration_s=duration_s, gravity_compensation=False)
    while True:
        if stop.is_set():
            raise CommandRejected('Position probe stopped by operator/peer')
        elapsed = clock()-start
        if elapsed > duration_s:
            break
        target = recipe(elapsed, role)
        with deadline(.4):
            measured, health = robot.sft_home.feedback().refresh_disabled()
            if health.get('temperature_max') is not None:thermal_pretrip(float(health['temperature_max']),'position_probe')
            measured = sample_check(measured, target, previous)
            action = measured_hold_action(robot, target)
            sent = robot.send_action(action)
            if set(sent) != set(action) or not np.allclose(
                    [sent[j+'.pos'] for j in JOINTS], target, rtol=0, atol=1e-7):
                raise CommandRejected('Native sender changed the position probe target')
        emit('position_probe_sample', elapsed_s=elapsed, physical_deg=measured.tolist(),
             target_physical_deg=target.tolist(), health=health)
        previous = measured.copy()
        count += 1
        sleep(.05)
    if count < 100:
        raise CommandRejected('Insufficient position probe samples')
    emit('position_probe_complete', elapsed_s=clock()-start, samples=count)


def probe_owner(spec, emit, stop):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .registered_arm import registration
    from .lifecycle import make_follower
    arm = registration(spec.role)
    config = SeeedB601RSFollowerConfig(id=arm['robot_id'], port=arm['interface'],
        can_adapter='socketcan', calibration_dir=arm['calibration'].parent, cameras={})
    robot = make_follower(config, emit, lock_owned=True, registered_role=spec.role,
        operation='position_probe', startup_reason='probe_startup', stop_event=stop)
    connect = robot.connect

    def connect_then_probe():
        connect()  # Original measured hold, enable and verified native home FIRST.
        run_probe(robot, spec.role, emit, stop)
    robot.connect = connect_then_probe
    return robot


def preflight_pose(reports, *, check_pose=None):
    for role, report in reports.items():
        if report['blockers']:
            raise CommandRejected('Disabled position probe preflight rejected: '+role)
        last = report['samples'][-1]
        q = [last[i]['position_deg'] for i in range(1,8)]
        if check_pose is None:
            parked_pose_check(q)
        else:
            check_pose(q)
        if any(last[i]['mode'] != 0 or last[i]['flags'] != 0 for i in range(1,8)):
            raise CommandRejected('Position probe requires both arms disabled and fault-free')


def motion_result(samples, role):
    """Require measured response, not merely successful command submission."""
    baseline = [r['physical_deg'] for r in samples if r['elapsed_s'] < 2.]
    ending = [r['physical_deg'] for r in samples if r['elapsed_s'] >= 20.]
    if not baseline or not ending:
        return dict(response_verified=False, reason='Missing baseline/return samples')
    anchor = np.mean(baseline, axis=0)
    returned = np.mean(ending, axis=0)
    displacement = {}
    if role == 'leader':
        for axis,start in ((1,3.),(2,11.)):
            segment = [r for r in samples if start <= r['elapsed_s'] <= start+8.]
            displacement[JOINTS[axis]] = (max(r['physical_deg'][axis] for r in segment)-anchor[axis]) if segment else 0.
        moved = all(.15 <= v <= 1. for v in displacement.values())
    else:
        moved = np.max(np.ptp([r['physical_deg'] for r in samples],axis=0)) <= .3
    return_error = float(np.max(np.abs(returned-anchor)))
    return dict(response_verified=bool(moved and return_error <= .3),
        baseline_deg=anchor.tolist(), returned_deg=returned.tolist(),
        measured_excursion_deg=displacement, return_to_baseline_error_deg=return_error)


def execute_probe(output_dir):
    from .access import require_hardware_available
    from .dual_session import ArmOwner, DualArmSession
    from .maintenance import preflight
    from .registered_arm import registration
    require_hardware_available('position_probe')
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        before = preflight()
        (output_dir/'preflight.json').write_text(json.dumps(before, indent=2)+'\n')
        preflight_pose(before)
    except BaseException as exc:
        (output_dir/'summary.json').write_text(json.dumps(dict(passed=False,
            stage='preflight', motor_enable_sent=False, error=f'{type(exc).__name__}: {exc}'),indent=2)+'\n')
        raise
    owners = [ArmOwner(r, registration(r)['interface'], probe_owner,
                      runtime_factory=None, factory_receives_stop=True) for r in ('follower','leader')]
    pair = DualArmSession(owners, output_dir=output_dir/'owners')
    error = None
    try:
        with pair:
            pass
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
    postflight_error = None
    try:
        after = preflight()
    except BaseException as exc:
        after = {}
        postflight_error = f'{type(exc).__name__}: {exc}'
    (output_dir/'postflight.json').write_text(json.dumps(after, indent=2)+'\n')
    roles = {}
    for role in ('follower','leader'):
        path = output_dir/'owners'/(role+'.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        events = [r['event'] for r in rows]
        order = ['probe_startup_home_complete','position_probe_complete',
                 'shutdown_home_complete','disable_started','disconnected','owner_closed']
        ordered = all(events.count(e)==1 for e in order) and [events.index(e) for e in order] == sorted(events.index(e) for e in order)
        samples = [r for r in rows if r['event']=='position_probe_sample']
        closed = bool(rows) and rows[-1]['event']=='owner_closed' and rows[-1].get('ok') is True
        response = motion_result(samples,role)
        roles[role] = dict(passed=ordered and closed and len(samples)>=100 and response['response_verified'],
            home_before_disable_verified=ordered, owner_closed_ok=closed, samples=len(samples),
            motion_response=response,
            measured_min_deg=np.min([r['physical_deg'] for r in samples],axis=0).tolist() if samples else None,
            measured_max_deg=np.max([r['physical_deg'] for r in samples],axis=0).tolist() if samples else None,
            max_target_deg=np.max([r['target_physical_deg'] for r in samples],axis=0).tolist() if samples else None)
    disabled = len(after)==2 and all(not h['blockers'] and all(v['mode']==0 and v['flags']==0 for v in h['samples'][-1].values()) for h in after.values())
    report = dict(test='native half-degree position commissioning probe', error=error,
        owner_errors=pair.errors, roles=roles, final_all_disabled=disabled, postflight_error=postflight_error,
        gravity_or_manual_test=False, gravity_reference_verified=False,
        total_torque_clamp_verified=False, output_directory=str(output_dir))
    report['passed'] = error is None and not pair.errors and disabled and all(r['passed'] for r in roles.values())
    (output_dir/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
