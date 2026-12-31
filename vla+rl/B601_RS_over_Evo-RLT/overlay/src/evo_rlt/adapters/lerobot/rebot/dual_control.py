"""Homogeneous Rebot control primitives, independent of recording/model loading.

No live factory or motion CLI is registered by this module. Runtime owners are
opt-in; ordinary single-arm and lifecycle-only sessions keep their old behavior.
Manual gains/torque caps require an explicit profile and supervised validation.
"""
from dataclasses import dataclass
import math
import logging
import threading
import time

import numpy as np

from .home_geometry import B601HomeGeometry, leader_table_safe_target
from .joints import JOINTS
from .lifecycle import CommandRejected,ThermalReturnRequired
from .thermal_policy import AUTO_HOME_C,DRIVER_DISABLE_C

KEYS = tuple(j + '.pos' for j in JOINTS)
SCALE = B601HomeGeometry().scale
POSITION_TRACKING_LIMIT_DEG=(5.,)*6+(15.,)
LEADER_STANDBY_PHYSICAL_DEG = (0.,) * 7
LEADER_TABLE_SAFE_MIN_Z_M = 0.055
LEADER_ALIGN_ARM_SPEED_DEG_S = 45.0
LEADER_ALIGN_GRIPPER_SPEED_DEG_S = 120.0
LEADER_STANDBY_ARM_SPEED_DEG_S = 35.0
LEADER_STANDBY_GRIPPER_SPEED_DEG_S = 90.0


def _step_coordinated(current, goal, *, dt, arm_speed, gripper_speed):
    """Move smoothly toward goal so all seven joints arrive together."""
    cur = vector(current)
    dt = min(max(float(dt), 0.0), 0.05)
    if dt <= 0.0:
        return cur.copy()
    diff = vector(goal) - cur
    max_step = np.array([arm_speed] * 6 + [gripper_speed], dtype=float) * dt
    scale = max(1.0, float(np.max(np.abs(diff) / np.maximum(max_step, 1e-9))))
    return cur + diff / scale


def vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError('Expected seven finite physical motor angles')
    return result


def physical_to_action(physical):
    return dict(zip(KEYS, (vector(physical) / SCALE).tolist()))


def action_to_physical(action):
    if set(action) != set(KEYS) or any(isinstance(action[k], (bool, str)) for k in KEYS):
        raise ValueError('Expected exactly seven numeric joint .pos actions')
    return vector([action[k] for k in KEYS]) * SCALE


@dataclass(frozen=True)
class ManualProfile:
    """Explicit commissioning parameters; there is deliberately no live default.

    Native motor gains and explicit FEEDFORWARD caps. Motor-internal Kp/Kd
    torque is not included in these software caps. The profile does not
    change the real robot configuration or homing gains.
    """
    damping: tuple
    feedforward_caps: tuple
    kp: tuple = (0.,)*6
    gravity_scale: tuple = (1.,)*6
    transition_seconds: float = 2.
    pose_hold: object = None

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["damping"]), tuple(data["feedforward_torque_caps_nm"]),
                   tuple(data.get("manual_kp", [0.]*6)),
                   tuple(data.get("gravity_scale", [1.]*6)), data.get("transition_seconds", 2.),
                   data.get("pose_hold", {}))

    def __post_init__(self):
        from .gravity_reference import six
        kp, scale = six(self.kp), six(self.gravity_scale)
        from .manual_pose_hold import PoseHoldConfig
        hold = self.pose_hold if isinstance(self.pose_hold,PoseHoldConfig) else PoseHoldConfig.from_dict({} if self.pose_hold is None else self.pose_hold)
        if hold.enabled and np.any(kp<=0):
            raise ValueError('Pose holding requires positive native manual Kp on all six arm joints')
        object.__setattr__(self,'pose_hold',hold)
        duration = self.transition_seconds
        if (np.any(kp < 0) or np.any(kp > 15) or np.any(scale < 0) or np.any(scale > 1.2)
                or isinstance(duration, (bool, str)) or not math.isfinite(duration)
                or not .5 <= duration <= 5.):
            raise ValueError("Invalid manual Kp, gravity scale or transition duration")
        object.__setattr__(self, "kp", tuple(kp.tolist()))
        object.__setattr__(self, "gravity_scale", tuple(scale.tolist()))
        object.__setattr__(self, "transition_seconds", float(duration))
        damping = vector(self.damping)
        caps = vector(self.feedforward_caps)
        if (np.any(caps <= 0) or np.any(damping <= 0)
                or np.any(damping > 10)):
            raise ValueError('Manual profile requires positive finite caps and damping <= 10')
        object.__setattr__(self, 'damping', tuple(damping.tolist()))
        object.__setattr__(self, 'feedforward_caps', tuple(caps.tolist()))


class DriverGravity:
    """Use the installed B601 driver's URDF and dynamics with FRESH angles.

    Unlike the native helper, missing joints/model data are errors, never zero
    torque fallbacks. Construction may load a model but never accesses a motor.
    """
    def __init__(self, robot, *, frame):
        from .gravity_reference import GravityFrame
        if not isinstance(frame, GravityFrame):
            raise ValueError('An explicit motor-to-model gravity frame is required')
        self.frame = frame
        from lerobot_robot_seeed_b601.gravity import load_dynamics_model, compute_generalized_gravity
        self.model = load_dynamics_model(urdf_path=robot.config.gravity_urdf_path)
        self.compute = compute_generalized_gravity
        joints = [j for j in self.model.joints if j.jtype in ('revolute', 'continuous')]
        if [j.name for j in joints] != [f'joint{i}' for i in range(1,7)]:
            raise ValueError('Unexpected native gravity model joint order')
        self.indices = [j.q_idx for j in joints]
        if len(self.indices) != 6 or len(set(self.indices)) != 6:
            raise ValueError('Gravity model must contain exactly six independent arm joints')
        if list(robot.motor_names) != list(JOINTS):
            raise ValueError('Unexpected motor order for the native gravity model')

    def __call__(self, physical):
        q = np.zeros(self.model.nq)
        q[self.indices] = self.frame.model_radians(vector(physical)[:6])
        torque = np.asarray(self.compute(model=self.model, q=q), dtype=float)
        return self.frame.motor_torque(torque[self.indices])


class B601ArmRuntime:
    """Run ONLY inside the motor owner's main thread after startup home.

    Manual commands use compliant gains through the same managed motor guards.
    No configuration/gain mutations: reset, fault hold and shutdown immediately
    retain the already-tested native position controller and homing behavior.
    """
    def __init__(self, robot, role, *, manual_profile=None, gravity=None):
        if getattr(robot, '_maintenance_home_only', False):
            raise CommandRejected('A maintenance-home driver cannot acquire a runtime controller')
        if (getattr(robot, '_position_probe', None) is not None
                or getattr(robot, '_compensation_probe', None) is not None):
            raise CommandRejected('A position probe driver cannot acquire a runtime controller')
        if role not in ('leader', 'follower'):
            raise ValueError('Unknown arm role')
        if not np.array_equal([robot.config.joint_directions[j] for j in JOINTS], SCALE):
            raise ValueError('Unexpected driver scale/directions')
        if role == 'follower' and manual_profile is not None:
            raise ValueError('Task arm cannot enter backdrivable mode')
        self.robot, self.role = robot, role
        self.profile, self.gravity = manual_profile, gravity
        self.limits = np.asarray([robot.config.joint_limits[j] for j in JOINTS], dtype=float)
        if (self.limits.shape != (7, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1])):
            raise ValueError('Invalid runtime motor limits')
        self.thread = threading.get_ident()
        self.mode = 'position'
        self.target = np.zeros(7)  # startup home's verified command, not an inferred pose
        self.pending = None
        self.last_epoch = 0
        self._validate_target(self.target)

    def _owner(self):
        if threading.get_ident() != self.thread or threading.current_thread() is not threading.main_thread():
            raise CommandRejected('Only the motor owner main thread may control an arm')
        life = self.robot.sft_home
        if not life.ready or life.closed or life.policy_blocked or life.failure:
            raise CommandRejected('Runtime commands rejected during home/stop/fault')

    def _validate_target(self, physical):
        target = vector(physical)
        if np.any(target < self.limits[:, 0]) or np.any(target > self.limits[:, 1]):
            raise ValueError('Physical target outside registered arm limits; no implicit driver clipping')
        return target

    def _validate_measured(self, physical):
        from .driver_limits import normalize_measured_boundary
        measured = normalize_measured_boundary(vector(physical), self.limits)
        if np.any(measured < self.limits[:, 0]) or np.any(measured > self.limits[:, 1]):
            raise ValueError('Measured pose outside registered arm limits')
        return measured

    def snapshot(self):
        self._owner()
        measured, health = self.robot.sft_home.feedback().refresh_disabled()
        return dict(physical=vector(measured).tolist(), commanded_physical=self.target.tolist(), sampled_monotonic=time.monotonic(),
                    mode=self.mode, manual_ready=self.mode == "manual",
                    position_ready=self.mode == "position",
                    runtime_mode=('leader_manual' if self.mode=='manual' else 'follower_position'),
                    health=health, limits=self.limits.tolist())

    def _manual_commands(self, measured):
        raise CommandRejected('Manual control requires the native leader runtime')

    def _send_manual(self, measured):
        raise CommandRejected('Manual control requires the native leader runtime')

    def prepare(self, *, epoch, physical, mode):
        self._owner()
        if type(epoch) is not int or epoch <= self.last_epoch or self.pending is not None:
            raise CommandRejected('Stale or overlapping dual-arm transaction')
        if mode not in ('position', 'manual'):
            raise CommandRejected('Unknown runtime mode')
        target = self._validate_target(physical)
        measured = self.snapshot()['physical']
        if mode == 'manual':
            self._manual_commands(measured)  # validate ALL seven before sending any
        else:
            self._validate_tracking(target, measured)
        self.pending = (epoch, target.copy(), mode)
        return dict(prepared=epoch)

    def commit(self, *, epoch):
        self._owner()
        if self.pending is None or self.pending[0] != epoch:
            raise CommandRejected('Unprepared dual-arm transaction')
        _, target, mode = self.pending
        previous = self.mode
        # First send succeeds before acknowledging a mode change. Partial motor
        # sends raise to the owner, which sets shared stop and invokes cleanup.
        self._send(target, mode)
        self.target, self.mode, self.last_epoch = target, mode, epoch
        self.pending = None
        self.robot.sft_home.emit('runtime_committed', epoch=epoch, mode=mode,
                                 previous_mode=previous, physical=target.tolist())
        return dict(committed=epoch, applied_monotonic=time.monotonic())

    def _validate_tracking(self, target, measured):
        observed=vector(measured);limits=np.asarray(POSITION_TRACKING_LIMIT_DEG);error=target-observed
        if np.any(np.abs(error)>limits):
            self.robot.sft_home.emit('runtime_tracking_rejected',runtime_role=self.role,
                target_physical_deg=vector(target).tolist(),measured_physical_deg=observed.tolist(),
                error_deg=error.tolist(),limits_deg=limits.tolist(),
                joints=[JOINTS[i] for i in np.flatnonzero(np.abs(error)>limits)])
            raise CommandRejected('Runtime position tracking error exceeded commissioning bound')
        return error.tolist()

    def _send(self, target, mode):
        measured = self.snapshot()['physical']
        if mode == 'position':
            self._validate_tracking(target, measured)
            self.robot.send_action(physical_to_action(target))
        else:
            self._send_manual(measured)

    def tick(self):
        self._owner()
        self._send(self.target, self.mode)

    def capture_hold(self,reason=None):
        self._owner()
        if self.mode!='position':
            raise CommandRejected('Base runtime can only hold its native position target')
        self.pending=None
        return dict(captured=True)

    def authorize_home(self):
        self._owner()
        return dict(home_authorized=True)

    def after_reset(self):
        self._owner()
        self.mode, self.target, self.pending = 'position', np.zeros(7), None


class DualRebotControl:
    """One parent-side sequencer for policy synchronization and manual following.

    S0/S1/S2 remains the recorder's responsibility. This layer exposes the
    existing set_manual_control/get_action/send_feedback contract. Transaction
    preparation validates BOTH owners before either receives a new target.
    OS/CAN scheduling is not hard real-time: measured dispatch skew is returned.
    """
    def __init__(self, session, *, max_speed_deg_s=None, alignment_tolerance_deg=None,
                 event=None, policy_sync_leader=True):
        if type(policy_sync_leader) is not bool:
            raise ValueError('policy_sync_leader must be boolean')
        if max_speed_deg_s is None and policy_sync_leader:
            max_speed_deg_s = 20.
        tolerance = (np.asarray([2.]*6+[5.]) if alignment_tolerance_deg is None
                     else np.broadcast_to(np.asarray(alignment_tolerance_deg,dtype=float),(7,)).copy())
        if (max_speed_deg_s is not None and (not math.isfinite(max_speed_deg_s) or not 0 < max_speed_deg_s <= 40)):
            raise ValueError('Invalid commissioning speed bound')
        if (not np.isfinite(tolerance).all() or np.any(tolerance<=0) or np.any(tolerance>5)):
            raise ValueError('Invalid commissioning alignment bounds')
        self.session = session
        self.emit = event if event is not None else lambda *args, **kwargs: None
        self._clip_notice_shown = False
        self.max_speed = None if max_speed_deg_s is None else float(max_speed_deg_s)
        self.alignment_tolerance = tolerance
        self.policy_sync_leader = policy_sync_leader
        self.mode = 'position'
        self.epoch = 0
        self.last_target = None
        self.last_update = None
        self.last_leader_standby_at = None
        self.limits = None
        self.last_dispatch = None
        self.role_targets = None
        self.transition_mode = None
        self.manual_input_offset = None
        self.manual_position_offset = None

    def _snapshots(self):
        results = self.session.runtime_exchange('snapshot')
        now = time.monotonic()
        temperatures={}
        for role, s in results.items():
            if not 0 <= now - s['sampled_monotonic'] <= .25:
                raise CommandRejected(f'{role}: stale control snapshot')
            vector(s['physical'])
            temperature=s.get('health',{}).get('temperature_max')
            if temperature is not None:
                if not math.isfinite(float(temperature)):
                    raise CommandRejected(f'{role}: invalid temperature feedback')
                temperature=float(temperature)
                temperatures[role]=temperature
                if temperature>=DRIVER_DISABLE_C:
                    from .feedback import MotorFeedbackError
                    raise MotorFeedbackError(f'{role}: driver disable temperature {temperature:g} C')
        # Inspect every arm for a hard trip before selecting a healthy return.
        for role,s in results.items():
            if temperatures.get(role,0.)>=AUTO_HOME_C or s.get('thermal_return_requested'):
                raise ThermalReturnRequired(f'{role}: automatic thermal return at {temperatures.get(role,0.):g} C')
            if s.get('protective_hold'):
                raise CommandRejected(f'{role}: captured hold requires operator-confirmed return')
        return results

    def _initialize(self, snapshots):
        bounds = [np.asarray(s['limits'], dtype=float) for s in snapshots.values()]
        if any(b.shape != (7, 2) or not np.isfinite(b).all() for b in bounds):
            raise ValueError('Invalid dual-arm limits')
        self.limits = np.column_stack((np.maximum(bounds[0][:, 0], bounds[1][:, 0]),
                                      np.minimum(bounds[0][:, 1], bounds[1][:, 1])))
        if np.any(self.limits[:, 0] >= self.limits[:, 1]):
            raise ValueError('Arms have no common joint range')
        self.last_target = np.clip(vector(snapshots['follower']['physical']),
                                   self.limits[:, 0], self.limits[:, 1])
        now = time.monotonic()
        self.last_update = now
        self.last_leader_standby_at = now
        self.role_targets = {r: vector(s['physical']).copy() for r, s in snapshots.items()}

    def _aligned(self, snapshots, expected_offset=None):
        offset = np.zeros(7) if expected_offset is None else vector(expected_offset)
        delta = np.abs((vector(snapshots['leader']['physical']) - vector(snapshots['follower']['physical'])) - offset)
        outside=np.flatnonzero(delta>self.alignment_tolerance)
        if len(outside):
            detail=', '.join(f'{JOINTS[i]}={delta[i]:.3f}>{self.alignment_tolerance[i]:.3f}deg' for i in outside)
            raise CommandRejected('Arms not aligned for handoff; controlled re-alignment is required: '+detail)

    def _position_tracking(self,snapshots):
        """Use the existing owner bounds against its last committed goal."""
        errors={}
        for role,s in snapshots.items():
            target=vector(s['commanded_physical']);measured=vector(s['physical'])
            error=target-measured;errors[role]=error.tolist()
            outside=np.flatnonzero(np.abs(error)>POSITION_TRACKING_LIMIT_DEG)
            if len(outside):
                self.emit('position_tracking_rejected',runtime_role=role,
                    target_physical_deg=target.tolist(),measured_physical_deg=measured.tolist(),
                    error_deg=error.tolist(),limits_deg=list(POSITION_TRACKING_LIMIT_DEG),
                    joints=[JOINTS[i] for i in outside])
                raise CommandRejected(f'{role}: runtime position tracking error exceeded existing owner bound')
        return errors

    def _handoff_snapshots(self):
        """Hold committed goals while dynamic lag settles; never move to align."""
        deadline=time.monotonic()+2.;waiting=False
        while True:
            snapshots=self._snapshots()
            if self.mode=='position':self._position_tracking(snapshots)
            expected_offset=(vector(snapshots['leader']['commanded_physical'])
                             -vector(snapshots['follower']['commanded_physical']))
            gap=np.abs((vector(snapshots['leader']['physical'])
                        -vector(snapshots['follower']['physical']))-expected_offset)
            if np.all(gap<=self.alignment_tolerance):
                if waiting:self.emit('handoff_alignment_settled',measured_gap_deg=gap.tolist())
                return snapshots
            if time.monotonic()>=deadline:self._aligned(snapshots, expected_offset=expected_offset)
            if not waiting:
                self.emit('handoff_alignment_wait',measured_gap_deg=gap.tolist(),
                    tolerance_deg=self.alignment_tolerance.tolist(),timeout_s=2.,targets_unchanged=True)
                waiting=True
            time.sleep(.02)

    def _command(self, physical, *, manual, targets=None):
        physical = vector(physical)
        self.epoch += 1
        targets = {r: physical for r in ('leader', 'follower')} if targets is None else targets
        payloads = {r: dict(epoch=self.epoch, physical=vector(targets[r]).tolist(),
                    mode='manual' if manual and r == 'leader' else 'position')
                    for r in ('leader', 'follower')}
        prepared = self.session.runtime_exchange('prepare', payloads)
        if any(s.get('prepared') != self.epoch for s in prepared.values()):
            raise CommandRejected('Missing dual-arm prepare acknowledgement')
        applied = self.session.runtime_exchange('commit', {r: dict(epoch=self.epoch) for r in payloads})
        if any(s.get('committed') != self.epoch for s in applied.values()):
            raise CommandRejected('Missing dual-arm commit acknowledgement')
        stamps = [s['applied_monotonic'] for s in applied.values()]
        self.last_dispatch = dict(epoch=self.epoch, skew_s=max(stamps)-min(stamps))
        self.last_target, self.last_update = physical.copy(), time.monotonic()
        self.role_targets = {r: vector(targets[r]).copy() for r in targets}
        return physical_to_action(physical)

    def send_role_action(self, role, action):
        """Fulfil one native device contract while the other owner keeps its target.

        Policy synchronization uses send_policy_action's shared transaction.
        A follower send or leader feedback never implicitly broadcasts its goal.
        """
        def send():
            if role not in ('leader', 'follower') or self.mode != 'position' or self.transition_mode is not None:
                raise CommandRejected('Individual position sends require position mode')
            snapshots = self._snapshots()
            if self.last_target is None:
                self._initialize(snapshots)
            desired = np.clip(action_to_physical(action), self.limits[:, 0], self.limits[:, 1])
            if self.max_speed is None:
                target = desired.copy()
            else:
                dt = min(max(time.monotonic()-self.last_update, 0.), .05)
                previous = self.role_targets[role]
                target = previous + np.clip(desired-previous, -self.max_speed*dt, self.max_speed*dt)
            targets = dict(self.role_targets, **{role: target})
            self._command(targets['follower'], manual=False, targets=targets)
            return physical_to_action(target)
        return self._guarded(send)

    def _guarded(self, operation):
        try:
            return operation()
        except ThermalReturnRequired as exc:
            self._automatic_thermal_return(exc)
            raise
        except BaseException:
            self.session.request_stop()  # both owners park even if caller forgets finally
            raise

    def _automatic_thermal_return(self,reason):
        try:
            self.emit('automatic_thermal_return_requested',reason=str(reason),threshold_c=AUTO_HOME_C)
            print(f'[温度自动回零] 已达到{AUTO_HOME_C:g}°C；停止策略和手推，捕获保持后自动回零，请停止触碰。',flush=True)
            self.session.runtime_exchange('capture_hold',
                {r:dict(reason=reason) for r in ('leader','follower')})
        finally:self.session.request_stop()

    def _limited_target(self, desired, *, now=None):
        if self.max_speed is None:
            return np.asarray(desired, dtype=float).copy()
        now = time.monotonic() if now is None else now
        dt = min(max(now - self.last_update, 0.), .05)
        return self.last_target + np.clip(desired-self.last_target,
                                          -self.max_speed*dt, self.max_speed*dt)

    def _manual_following_target(self,desired,measured,now):
        if self.max_speed is None:
            return np.clip(vector(desired),self.limits[:,0],self.limits[:,1])
        measured=vector(measured);desired=vector(desired)
        dt=min(max(now-self.last_update,0.),.05);step=self.max_speed*dt
        following_room=np.array([4.]*6+[12.])
        low=np.maximum.reduce([self.limits[:,0],self.last_target-step,measured-following_room])
        high=np.minimum.reduce([self.limits[:,1],self.last_target+step,measured+following_room])
        if np.any(low>high):
            raise CommandRejected('No safe intersection of manual velocity, joint and tracking envelopes')
        return np.clip(desired,low,high)

    def send_policy_action(self, action):
        def send():
            if self.mode != 'position' or self.transition_mode is not None:
                raise CommandRejected('Policy command received during manual intervention')
            snapshots = self._snapshots()
            if self.last_target is None:
                if self.policy_sync_leader:
                    self._aligned(snapshots)  # One startup admission, not a per-frame lag limit.
                self._initialize(snapshots)
            tracking=self._position_tracking(snapshots)
            desired = action_to_physical(action)
            # Match the native B601 policy boundary behavior, once for BOTH
            # arms. Never expand the physical limits or alter calibration.
            bounded = np.clip(desired, self.limits[:, 0], self.limits[:, 1])
            limited = self._limited_target(bounded)
            clipped = [dict(joint=JOINTS[i], requested_deg=float(desired[i]),
                            bounded_deg=float(bounded[i]), excess_deg=float(desired[i]-bounded[i]))
                       for i in np.flatnonzero(desired != bounded)]
            targets = None
            leader_target = limited
            if not self.policy_sync_leader:
                now = time.monotonic()
                dt = .02 if self.last_leader_standby_at is None else (now - self.last_leader_standby_at)
                standby_goal = np.clip(vector(LEADER_STANDBY_PHYSICAL_DEG), self.limits[:, 0], self.limits[:, 1])
                leader_target = np.clip(
                    _step_coordinated(self.role_targets['leader'], standby_goal, dt=dt,
                                      arm_speed=LEADER_STANDBY_ARM_SPEED_DEG_S,
                                      gripper_speed=LEADER_STANDBY_GRIPPER_SPEED_DEG_S),
                    self.limits[:, 0], self.limits[:, 1],
                )
                self.last_leader_standby_at = now
                targets = {'follower': limited, 'leader': leader_target}
            extra = ({} if self.policy_sync_leader else
                     dict(policy_sync_leader=False, leader_target_physical_deg=leader_target.tolist()))
            self.emit('policy_target_clipped' if clipped else 'policy_target',
                epoch=self.epoch+1, requested_action=physical_to_action(desired),
                requested_physical_deg=desired.tolist(), bounded_physical_deg=bounded.tolist(),
                limited_physical_deg=limited.tolist(), common_limits_deg=self.limits.tolist(),
                measured_physical_deg={r:s['physical'] for r,s in snapshots.items()},
                tracking_error_deg=tracking,
                measured_gap_deg=np.abs(vector(snapshots['leader']['physical'])-vector(snapshots['follower']['physical'])).tolist(),
                clipped_joints=clipped, **extra)
            if clipped and not self._clip_notice_shown:
                logging.getLogger(__name__).warning(
                    'Policy target clipped to unchanged common physical limits: %s', clipped)
                self._clip_notice_shown = True
            sent = self._command(limited, manual=False, targets=targets)
            self.emit('policy_applied', action=sent, **self.last_dispatch)
            return sent
        return self._guarded(send)

    def _align_leader_before_manual(self):
        """Lock follower in place and move leader to table-safe follower pose before SPACE entry."""
        if self.transition_mode is not None:
            raise CommandRejected('A controller transition is already active')
        snapshots = self._snapshots()
        if self.last_target is None:
            self._initialize(snapshots)
        follower_hold = np.clip(vector(snapshots['follower']['commanded_physical']),
                                self.limits[:, 0], self.limits[:, 1])
        leader_goal = leader_table_safe_target(
            follower_hold,
            min_z_m=LEADER_TABLE_SAFE_MIN_Z_M,
            lower_shoulder_deg=float(self.limits[1, 0]),
        )
        leader_goal = np.clip(leader_goal, self.limits[:, 0], self.limits[:, 1])
        leader_cur = np.clip(vector(snapshots['leader']['commanded_physical']),
                             self.limits[:, 0], self.limits[:, 1])
        leader_meas = vector(snapshots['leader']['physical'])
        arm_gap = float(np.max(np.abs(leader_goal[:6] - leader_meas[:6])))
        grp_gap = float(abs(leader_goal[6] - leader_meas[6]))
        if arm_gap <= 2.0 and grp_gap <= 5.0 and np.max(np.abs(leader_goal - leader_cur)) <= 1.0:
            if not np.allclose(leader_cur, leader_goal, atol=1e-6):
                self._command(follower_hold, manual=False,
                              targets={'follower': follower_hold, 'leader': leader_goal})
            return
        print('[接管对齐中] 从臂已锁定当前位置，主臂正在自动对齐（请勿触碰主臂）...', flush=True)
        self.emit('leader_align_started',
                  follower_hold_physical_deg=follower_hold.tolist(),
                  leader_start_physical_deg=leader_meas.tolist(),
                  leader_goal_physical_deg=leader_goal.tolist(),
                  table_safe_shoulder_lift_delta_deg=float(follower_hold[1] - leader_goal[1]))
        prev_t = time.monotonic()
        deadline = prev_t + 12.0
        while not np.allclose(leader_cur, leader_goal, atol=1e-4):
            time.sleep(.02)
            now = time.monotonic()
            if now >= deadline:
                raise CommandRejected('Leader automatic alignment timed out before reaching target')
            self._snapshots()
            step_dt = now - prev_t
            if step_dt <= 0.0:
                step_dt = .02
            prev_t = now
            leader_cur = np.clip(
                _step_coordinated(leader_cur, leader_goal, dt=step_dt,
                                  arm_speed=LEADER_ALIGN_ARM_SPEED_DEG_S,
                                  gripper_speed=LEADER_ALIGN_GRIPPER_SPEED_DEG_S),
                self.limits[:, 0], self.limits[:, 1],
            )
            self._command(follower_hold, manual=False,
                          targets={'follower': follower_hold, 'leader': leader_cur})
        settle_deadline = time.monotonic() + 1.0
        settle_tol = np.maximum(self.alignment_tolerance, np.array([5.]*6 + [15.]))
        while True:
            snapshots = self._snapshots()
            err = np.abs(vector(snapshots['leader']['physical']) - leader_goal)
            if np.all(err <= settle_tol):
                break
            if time.monotonic() >= settle_deadline:
                if np.max(err[:6]) > 8.0:
                    raise CommandRejected('Leader blocked during automatic alignment')
                logging.getLogger(__name__).warning(
                    'Leader alignment settle residual (continuing): max_arm=%.2f deg, gripper=%.2f deg',
                    float(np.max(err[:6])), float(err[6]),
                )
                break
            self._command(follower_hold, manual=False,
                          targets={'follower': follower_hold, 'leader': leader_goal})
            time.sleep(.02)
        self.emit('leader_align_completed',
                  leader_goal_physical_deg=leader_goal.tolist(),
                  leader_measured_physical_deg=snapshots['leader']['physical'])

    def begin_manual_control(self, enabled):
        """Begin the shared transition; retain the last committed motor goals."""
        def begin():
            if type(enabled) is not bool:
                raise ValueError('Manual mode must be boolean')
            if self.transition_mode is not None:
                raise CommandRejected('A controller transition is already active')
            requested = 'manual' if enabled else 'position'
            if self.mode == requested:
                return False
            snapshots = self._handoff_snapshots()
            if self.last_target is None:
                self._initialize(snapshots)
            # These are the owners' already committed goals, NOT a queued
            # policy chunk and NOT loaded encoder poses with static error.
            targets={r:vector(s['commanded_physical']).copy() for r,s in snapshots.items()}
            target=targets['follower'].copy()
            offset=targets['leader']-target if enabled else self.manual_position_offset
            if offset is None:raise CommandRejected('Missing manual command anchor')
            if not enabled:
                if self.policy_sync_leader:
                    targets['leader']=target+offset
                else:
                    targets['leader']=np.clip(vector(snapshots['leader']['physical']),
                                              self.limits[:,0], self.limits[:,1])
            if any(np.any(q<self.limits[:,0]) or np.any(q>self.limits[:,1]) for q in targets.values()):
                raise CommandRejected('Committed handoff target outside common limits')
            self.emit('manual_switch_requested', enabled=enabled, epoch=self.epoch+1,
                measured_physical_deg={r: s['physical'] for r, s in snapshots.items()},
                hold_physical_deg=target.tolist(),role_targets_deg={r:q.tolist() for r,q in targets.items()})
            self._command(target, manual=enabled,targets=targets)
            self.mode=requested;self.transition_mode=requested
            self.manual_input_offset=None
            self.manual_position_offset=offset.copy() if enabled else None
            return True
        return self._guarded(begin)

    def _complete_manual_control(self,snapshots):
        if self.transition_mode is None:
            raise CommandRejected('No controller transition to complete')
        enabled=self.transition_mode=='manual'
        if not snapshots['leader'].get('manual_ready' if enabled else 'position_ready'):
            raise CommandRejected('Controller transition has not settled')
        if enabled:
            # Calibrate the hand-input origin ONCE after the supported entry
            # settles. A stationary hand produces the existing follower goal.
            self.manual_input_offset=self.last_target-vector(snapshots['leader']['physical'])
        else:
            self.last_leader_standby_at=time.monotonic()
        self.transition_mode=None
        self.emit('manual_entered' if enabled else 'manual_released',
            hold_physical_deg=self.last_target.tolist(),
            manual_input_offset_deg=None if self.manual_input_offset is None else self.manual_input_offset.tolist(),
            **self.last_dispatch)

    def complete_manual_control(self):
        return self._guarded(lambda:self._complete_manual_control(self._snapshots()))

    def set_manual_control(self, enabled):
        def switch():
            if enabled and not self.policy_sync_leader and self.mode != 'manual':
                self._align_leader_before_manual()
            if not self.begin_manual_control(enabled):return
            if enabled:
                # One physical handoff for trial and production. Do not expose
                # human input to the recorder until the owner finishes its fade.
                timeout=float(self._snapshots()['leader'].get('manual_transition_timeout_s',6.))
                if not .5<=timeout<=30.:
                    raise CommandRejected('Invalid manual transition timeout')
                deadline = time.monotonic()+timeout
                while True:
                    snapshots = self._snapshots();status=snapshots['leader']
                    self.emit('manual_transition_sample',physical_deg=status['physical'],
                        pose_state=status.get('manual_pose_state'),target_deg=status.get('last_manual_target_deg'),
                        target_source=status.get('manual_target_source'),manual_ready=status.get('manual_ready'))
                    if status.get('manual_ready'):
                        break
                    if time.monotonic() >= deadline:
                        raise CommandRejected('Leader manual transition did not settle')
                    time.sleep(.02)
            else:
                # S1 -> S2 is a real controller transition, not just a mode
                # flag.  Wait until can1 has faded feedforward/compliant gains
                # out and restored the native follower-position controller.
                deadline = time.monotonic()+6.
                while True:
                    snapshots = self._snapshots();status=snapshots['leader']
                    self.emit('position_transition_sample',physical_deg=status['physical'],
                        runtime_mode=status.get('runtime_mode'),
                        transition_fraction=status.get('position_transition_fraction'),
                        position_ready=status.get('position_ready'))
                    if status.get('position_ready'):
                        break
                    if time.monotonic() >= deadline:
                        raise CommandRejected('Leader position transition did not settle')
                    time.sleep(.02)
            self._complete_manual_control(snapshots)
        return self._guarded(switch)

    def get_action(self):
        def read():
            if self.mode != 'manual' or self.transition_mode is not None or self.manual_input_offset is None:
                raise CommandRejected('Leader input requested outside manual mode')
            snapshots = self._snapshots()
            measured = vector(snapshots['leader']['physical'])
            # Explicitly bound the user's physical input to the COMMON range.
            # E.g. leader -2 deg shoulder cannot command follower below 0 deg.
            desired = np.clip(measured+self.manual_input_offset, self.limits[:, 0], self.limits[:, 1])
            self.emit('manual_input', measured_physical_deg=measured.tolist(),
                bounded_physical_deg=desired.tolist(), mapping_offset_deg=self.manual_input_offset.tolist(),rate_limit_applied=False)
            # Reading human input must not consume the sender's time budget.
            # Bound its range here; rate-limit once, when dispatching it.
            return physical_to_action(desired)
        return self._guarded(read)

    def send_manual_action(self, action):
        def send():
            if self.mode != 'manual' or self.transition_mode is not None or self.manual_input_offset is None:
                raise CommandRejected('Manual action outside intervention')
            desired = action_to_physical(action)
            if np.any(desired < self.limits[:, 0]) or np.any(desired > self.limits[:, 1]):
                raise CommandRejected('Processed manual action outside common limits')
            snapshots=self._snapshots()
            observed=vector(snapshots['follower']['physical'])
            planned_at = time.monotonic()
            limited = self._manual_following_target(desired,observed,planned_at)
            self.emit('manual_target', epoch=self.epoch+1, requested_action=action,
                follower_measured_physical_deg=observed.tolist(),
                limited_physical_deg=limited.tolist(),following_command_room_deg=[4.]*6+[12.])
            sent = self._command(limited, manual=True)
            # _command waits for BOTH acknowledgements. Excluding that wait
            # every frame made a 20 deg/s setting behave like a slower rate.
            # Keep the same speed and 50 ms catch-up cap, using consecutive
            # target planning times. Only advance after a successful commit.
            self.last_update = planned_at
            self.emit('manual_applied', action=sent, **self.last_dispatch)
            return sent
        return self._guarded(send)

    def reset(self):
        self.session.reset()
        self.mode, self.last_target, self.last_update = 'position', None, None
        self.last_leader_standby_at = None
        self.role_targets = None
        self.transition_mode=self.manual_input_offset=self.manual_position_offset=None

    def close(self):
        self.session.close()
