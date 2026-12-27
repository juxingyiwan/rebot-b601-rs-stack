"""Optional quiet-pose latch for a gravity-supported human intervention.

No motor, torque calculation, hand-contact detection or policy transition.
Position-derived velocity selects FOLLOW/HOLD; existing gains and gravity stay
with the native leader runtime. This is not an approval of physical hovering.
"""
from dataclasses import dataclass
import math
import numpy as np
from .lifecycle import CommandRejected


@dataclass(frozen=True)
class PoseHoldConfig:
    enabled: bool = False
    quiet_speed_deg_s: float = .5
    release_speed_deg_s: float = 2.
    settle_seconds: float = .3

    @classmethod
    def from_dict(cls,data):
        if not isinstance(data,dict):raise ValueError('Invalid pose-hold configuration')
        return cls(**data)

    def __post_init__(self):
        values=(self.quiet_speed_deg_s,self.release_speed_deg_s,self.settle_seconds)
        if (type(self.enabled) is not bool or any(isinstance(v,(bool,str)) or not math.isfinite(v) for v in values)
                or not 0<self.quiet_speed_deg_s<self.release_speed_deg_s<=10.
                or not .1<=self.settle_seconds<=2.):
            raise ValueError('Invalid pose-hold thresholds')

    def summary(self):
        return dict(enabled=self.enabled,quiet_speed_deg_s=self.quiet_speed_deg_s,
                    release_speed_deg_s=self.release_speed_deg_s,settle_seconds=self.settle_seconds)


class ManualPoseHold:
    def __init__(self,config):
        self.config=config
        self.reset()

    def reset(self):
        self.target=None;self.quiet_since=None;self.last_time=None;self.state='FOLLOW'
        self.begun=False;self.capture_reason=None
        self.release_armed=False;self.hold_quiet_since=None

    def begin(self,measured):
        self.reset()
        if not self.config.enabled:return
        q=np.asarray(measured,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all():
            raise CommandRejected('Invalid measured manual-entry pose')
        self.begun=True;self.target=q[:6].copy();self.state='HOLD';self.capture_reason='entry'

    def command(self,measured,velocity_deg_s,now,*,active,allow_release=True):
        q,v=[np.asarray(x,dtype=float) for x in (measured,velocity_deg_s)]
        if q.shape!=(7,) or v.shape!=(7,) or not np.isfinite(q).all() or not np.isfinite(v).all() or not math.isfinite(now):
            raise CommandRejected('Invalid pose-hold observation')
        if not self.config.enabled:
            self.reset();return q.copy()
        if not self.begun:
            self.state='STARTUP';return q.copy()
        if self.last_time is not None and not 0<=now-self.last_time<=.25:
            raise CommandRejected('Invalid pose-hold observation interval')
        self.last_time=now
        speed=float(np.max(np.abs(v[:6])))
        if type(active) is not bool or type(allow_release) is not bool:
            raise CommandRejected('Invalid pose-hold release authorization')
        if self.target is not None:
            # A newly captured arm may settle under its load. That motion must
            # not immediately release its own fixed target. Rearm only after
            # a quiet dwell AND an independently checked support/PD margin.
            if not active or not allow_release:
                self.release_armed=False;self.hold_quiet_since=None
            elif not self.release_armed:
                if speed<=self.config.quiet_speed_deg_s:
                    if self.hold_quiet_since is None:self.hold_quiet_since=now
                    elif now-self.hold_quiet_since>=self.config.settle_seconds:
                        self.release_armed=True
                else:self.hold_quiet_since=None
            elif speed>self.config.release_speed_deg_s:
                self.target=None;self.quiet_since=None;self.capture_reason=None
                self.release_armed=False;self.hold_quiet_since=None
        if self.target is None:
            self.state='FOLLOW'
            if active and speed<=self.config.quiet_speed_deg_s:
                if self.quiet_since is None:self.quiet_since=now
                elif now-self.quiet_since>=self.config.settle_seconds:
                    self.target=q[:6].copy();self.capture_reason='quiet'
                    self.release_armed=False;self.hold_quiet_since=None
            else:self.quiet_since=None
        command=q.copy()
        if self.target is not None:
            self.state='HOLD';command[:6]=self.target
        return command
