"""Native follower policy position guards, independent of either inference CLI."""
import time
import numpy as np
from .dual_control import vector
from .joints import JOINTS
from .lifecycle import CommandRejected
from .position_probe import PositionProbeScope


def task_tracking(target,measured,bounds):
    from .driver_limits import normalize_measured_boundary
    bounds=np.asarray(bounds,dtype=float)
    q=normalize_measured_boundary(vector(measured),bounds);target=vector(target)
    error=target-q
    return error.tolist()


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
