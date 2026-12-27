"""A configuration view over the installed follower's native MIT sender.

It owns no connection, motor, lifecycle, gravity algorithm or damping loop.
The real robot keeps its position configuration even during nested cleanup.
"""
from copy import copy
import math
import threading

import numpy as np

from .dual_control import physical_to_action, vector, action_to_physical
from .joints import JOINTS
from .lifecycle import CommandRejected


class _PassiveGripperMotor:
    """Motor view: only reduce pure native damping, never inject active torque."""
    def __init__(self,motor):self.motor=motor
    def __getattr__(self,name):return getattr(self.motor,name)
    def send_mit(self,p,v,kp,kd,tau):
        if (p,v,kp,kd,tau)!=(0,0,0,1.5,0.):
            raise CommandRejected('Passive gripper expected pure native damping')
        return self.motor.send_mit(0,0,0,.3,0.)


class NativeManualSender:
    def __init__(self, robot):
        from lerobot_robot_seeed_b601 import SeeedB601RSFollower
        if getattr(robot, '_position_probe', None) is not None:
            raise CommandRejected('A position probe driver cannot acquire a manual sender')
        self.driver = SeeedB601RSFollower
        self.robot = robot
        # Only the parameter object is copied. All native motor sends still
        # use the original ReleaseGuards and original lifecycle/owner.
        self.config = copy(robot.config)
        self.config.gravity_compensation = True
        self.motor_names = robot.motor_names
        self.motor_type = robot.motor_type
        self.motors = robot.motors
        self.bus = robot.bus
        self._in_safe_zero = False
        self._prepared = None
        self.owner = threading.get_ident()

    def _owner(self):
        life = self.robot.sft_home
        if (threading.get_ident() != self.owner
                or threading.current_thread() is not threading.main_thread()
                or not life.ready or life.closed or life.policy_blocked or life.failure
                or getattr(self.robot, '_maintenance_home_only', False)):
            raise CommandRejected('Native manual sender requires the ready motor owner')

    @property
    def feedforward(self):
        return list(self._prepared['gravity'].values())+[self._prepared['gripper']]

    def reset(self):
        self._prepared = None
        for name in ('_gripper_prev_target_pos', '_gripper_prev_filtered_target_vel',
                     '_gripper_prev_state_pos'):
            self.__dict__.pop(name, None)

    @property
    def is_connected(self):
        return self.robot.is_connected

    def _check_motor_temperatures(self, *args, **kwargs):
        return self.robot._check_motor_temperatures(*args, **kwargs)

    def _gravity_feedforward(self):
        return self._prepared['gravity']

    def mit_output_torque_limit(self, motor, target):
        # All seven outputs were checked before the first native motor send.
        return self._prepared['gripper']

    def prepare(self, physical, *, kp, kd, gravity, gripper_kp, gripper_kd,
                gripper_feedforward_limit,gripper_motor_kd=1.5):
        self._owner()
        self._prepared = None
        physical = vector(physical)
        bounds = np.asarray([self.config.joint_limits[j] for j in JOINTS], dtype=float)
        if np.any(physical < bounds[:, 0]) or np.any(physical > bounds[:, 1]):
            raise CommandRejected('Native manual target outside registered physical limits')
        kp, kd, gravity = [np.asarray(x, dtype=float) for x in (kp, kd, gravity)]
        if any(x.shape != (6,) or not np.isfinite(x).all() for x in (kp, kd, gravity)):
            raise CommandRejected('Invalid native manual parameters')
        if np.any(kp < 0) or np.any(kd <= 0):
            raise CommandRejected('Native manual mode requires nonnegative Kp and positive motor Kd')
        self.config.gravity_mit_kp = dict(zip(JOINTS[:6], kp.tolist()))
        self.config.gravity_mit_kd = dict(zip(JOINTS[:6], kd.tolist()))
        self.config.gripper_mit_kp = float(gripper_kp)
        self.config.gripper_mit_kd = float(gripper_kd)
        if (not all(math.isfinite(x) and x >= 0 for x in (gripper_kp, gripper_kd))
                or not math.isfinite(gripper_feedforward_limit) or gripper_feedforward_limit <= 0):
            raise CommandRejected('Invalid native gripper parameters')
        # Reuse the native gripper calculation, including its own torque cap.
        state = self.motors[JOINTS[6]].get_state()
        if state is None or not math.isfinite(state.pos) or not math.isfinite(state.vel):
            raise CommandRejected('Invalid native gripper feedback')
        gripper = self.driver.mit_output_torque_limit(self, self.motors[JOINTS[6]],
                                                     math.radians(physical[6]))
        if gripper is None or not math.isfinite(gripper) or abs(gripper) > gripper_feedforward_limit:
            raise CommandRejected('Invalid/excessive native gripper feedforward')
        if isinstance(gripper_motor_kd,bool) or gripper_motor_kd not in (.3,1.5):
            raise CommandRejected('Invalid passive gripper damping')
        if gripper_motor_kd==.3:
            if gripper_kp!=0. or gripper_kd!=0. or gripper!=0.:
                raise CommandRejected('Lower gripper damping requires passive zero torque')
            self.motors=dict(self.robot.motors)
            self.motors[JOINTS[6]]=_PassiveGripperMotor(self.robot.motors[JOINTS[6]])
        else:self.motors=self.robot.motors
        commissioning = (getattr(self.robot, '_compensation_probe', None)
                         or getattr(self.robot, '_supported_teleop', None)
                         or getattr(self.robot, '_handoff_probe',None))
        if commissioning is not None:
            commissioning.validate_prepared(physical, kp, kd, gravity, gripper)
        self._prepared = dict(action=physical_to_action(physical),
            gravity=dict(zip(JOINTS[:6], gravity.tolist())), gripper=float(gripper))

    def send(self):
        self._owner()
        if self._prepared is None:
            raise CommandRejected('Native manual send requires complete validation')
        prepared = self._prepared
        try:
            # Call the same installed send_action used by the follower. Its
            # MIT Kd executes in the motor; no host velocity enters torque.
            sent = self.robot.sft_home.send(
                lambda action: self.driver.send_action(self, action), prepared['action'])
            expected = action_to_physical(prepared['action'])
            if set(sent) != set(prepared['action']) or not np.allclose(
                    [sent[j+'.pos'] for j in JOINTS], expected, atol=1e-5, rtol=0):
                raise CommandRejected('Native sender changed the prepared physical targets')
            return sent
        finally:
            self._prepared = None
