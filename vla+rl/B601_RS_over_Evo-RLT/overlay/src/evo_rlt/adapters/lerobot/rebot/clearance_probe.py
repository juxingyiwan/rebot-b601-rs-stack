"""Fixed low-position clearance observation; no gravity or automatic clearance approval."""

from .feedback import TEMPERATURE_LIMIT_C
import math
import numpy as np
from .lifecycle import CommandRejected
from .position_probe import KP,KD,TRACKING_ERROR_DEG
DURATION_S=130.
CLEARANCE_TRACKING_ERROR_DEG=(2.,2.,3.5,3.,2.,2.)
CLEARANCE_SPEED_DEG_S=(2.,2.,2.,2.,3.,2.)
TARGET=np.array([0.,5.,5.,0.,0.,0.,0.])

def recipe(t):
    if not math.isfinite(t) or not 0<=t<=DURATION_S:raise CommandRejected('Clearance duration exceeded')
    rise=lambda x:(1-math.cos(math.pi*x))/2
    q=np.zeros(7)
    if t<30:q[1]=5*rise(t/30);phase='clearance_shoulder_approach'
    elif t<38:q[1]=5.;phase='clearance_shoulder_hold'
    elif t<68:q[1]=5.;q[2]=5*rise((t-38)/30);phase='clearance_elbow_approach'
    elif t<88:q[1:3]=5.;phase='clearance_hold'
    elif t<108:q[1]=5.;q[2]=5*(1-rise((t-88)/20));phase='clearance_elbow_return'
    elif t<128:q[1]=5*(1-rise((t-108)/20));phase='clearance_shoulder_return'
    else:phase='clearance_finish'
    return q,None,0.,phase

def validate_target(q):
    q=np.asarray(q,dtype=float)
    if q.shape!=(7,) or not np.isfinite(q).all() or np.any(q<0) or np.any(q>TARGET) or (q[2]>1e-10 and abs(q[1]-5.)>1e-10):
        raise CommandRejected('Clearance target outside fixed five-degree shoulder/elbow envelope')

def plan(*,execute=False):
    return dict(execute=execute,stage='clearance',duration_s=DURATION_S,target_bounds_deg=TARGET.tolist(),
        position_kp=list(KP),position_kd=list(KD),feedforward_caps_nm=[0.]*6,compensation_applied=False,
        clearance_verified=False,recipe='shoulder to 5deg in 30s + 8s hold; elbow to 5deg in 30s + 20s hold; elbow then shoulder return in 20s each + 2s settle; follower stays zero',
        stop=dict(tracking_error_deg=list(CLEARANCE_TRACKING_ERROR_DEG),encoder_speed_deg_s=list(CLEARANCE_SPEED_DEG_S),temperature_c=TEMPERATURE_LIMIT_C),
        pd_position_and_damping_bound_nm=[kp*math.radians(e)+kd*math.radians(v) for kp,kd,e,v in zip(KP,KD,CLEARANCE_TRACKING_ERROR_DEG,CLEARANCE_SPEED_DEG_S)],
        exit='existing verified native home on both arms before disable')

def effect_result(rows):
    before=[r['physical_deg'] for r in rows if r['elapsed_s']<1]
    held=[r['physical_deg'] for r in rows if 72<=r['elapsed_s']<87]
    if len(before)<5 or len(held)<100:return {'position_response':dict(passed=False,reason='Missing approach/hold samples')}
    delta=np.mean(held,axis=0)-np.mean(before,axis=0)
    spread=np.ptp(held,axis=0)
    ok=bool(np.all(delta[1:3]>=.5) and np.max(spread[:6])<=.2)
    return {'position_response':dict(passed=ok,measured_delta_deg=delta.tolist(),hold_peak_to_peak_deg=spread.tolist(),clearance_verified=False)}
