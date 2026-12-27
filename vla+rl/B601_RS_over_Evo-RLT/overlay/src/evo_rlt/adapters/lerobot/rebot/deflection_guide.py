"""Position-supported hand-guidance candidate, without velocity-triggered follow.

The target yields only to a spring deflection above an explicit torque band.
It never snaps to measured position. This is a force proxy, NOT a touch sensor:
gravity/feedforward error outside the band can still cause target motion. The
band and dynamic behaviour need physical validation before commissioning.
"""
import math
import numpy as np

from .lifecycle import CommandRejected

# Experimental force-proxy bands, not identified physical touch thresholds.
# Shoulder/elbow exceed the observed residuals; other poses remain unverified.
YIELD_NM=np.array([.5,2.,2.,1.,.5,.5])
LIGHT_YIELD_NM=np.array([.5,1.5,1.8,.625,.5,.5])
LIGHT_KD=np.array([3.,6.,6.,2.8,4.,4.])
# Wrist flex stays light through moderate hand speeds; other axes retain the
# established schedule. Full native wrist damping returns before the hard guard.
LIGHT_DAMPING_BEGIN_DEG_S=np.array([4.,4.,4.,12.,4.,4.])
LIGHT_DAMPING_FULL_DEG_S=np.array([12.,12.,12.,18.,12.,12.])


class DeflectionGuide:
    def __init__(self, target, *, kp, yield_nm, bounds, max_speed_deg_s=120.):
        self.target=np.asarray(target,dtype=float).copy()
        self.kp=np.asarray(kp,dtype=float).copy()
        self.yield_nm=np.asarray(yield_nm,dtype=float).copy()
        self.bounds=np.asarray(bounds,dtype=float).copy()
        self.max_speed=float(max_speed_deg_s)
        if (self.target.shape!=(7,) or self.kp.shape!=(6,) or self.yield_nm.shape!=(6,)
                or self.bounds.shape!=(7,2) or not all(np.isfinite(x).all()
                for x in (self.target,self.kp,self.yield_nm,self.bounds))
                or np.any(self.kp<=0) or np.any(self.yield_nm<=0)
                or np.any(self.bounds[:,0]>=self.bounds[:,1])
                or not math.isfinite(self.max_speed) or not 0<self.max_speed<=360.
                or np.any(self.target<self.bounds[:,0]) or np.any(self.target>self.bounds[:,1])):
            raise CommandRejected('Invalid deflection-guide parameters')
        self.state='LOCKED'
        self.previous=None
        self.force_proxy_nm=np.zeros(6)

    def update(self,t,q,velocity=None,*,allow_follow):
        q=np.asarray(q,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all() or not math.isfinite(t):
            raise CommandRejected('Invalid deflection-guide feedback')
        if np.any(q<self.bounds[:,0]-5.0) or np.any(q>self.bounds[:,1]+5.0):
            raise CommandRejected('Deflection-guide feedback outside physical limits')
        dt=0. if self.previous is None else t-self.previous
        if self.previous is not None:
            dt=min(max(dt, 1e-4), .5)
        self.previous=t
        error=q[:6]-self.target[:6]
        self.force_proxy_nm=self.kp*np.deg2rad(error)
        # Retain the spring deflection needed to balance the yield torque.
        # Each update relaxes existing spring energy, and cannot move the
        # target past the measured pose. No velocity term assists the motion.
        excess=np.maximum(np.abs(error)-np.rad2deg(self.yield_nm/self.kp),0.)
        step=np.sign(error)*np.minimum(excess,self.max_speed*dt) if allow_follow else np.zeros(6)
        self.target[:6]=np.clip(self.target[:6]+step,self.bounds[:6,0],self.bounds[:6,1])
        self.state='FOLLOW' if np.any(np.abs(step)>1e-10) else 'LOCKED'
        return self.target.copy()
