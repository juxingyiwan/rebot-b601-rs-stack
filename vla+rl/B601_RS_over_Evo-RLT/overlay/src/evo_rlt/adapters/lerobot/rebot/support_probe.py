"""Native-position, zero-feedforward support measurements; no automatic fit.

One recorded pose per invocation. Arrival requires a fresh contact-clearance
acknowledgement before two bidirectional sweeps. Existing owner capture/home
and hardware protections remain active throughout.
"""
import hashlib
import json
import math
import numpy as np

from .access import PROJECT_ROOT
from .joints import JOINTS
from .lifecycle import CommandRejected
from .manual_control import smooth
from .position_probe import KP, KD

ROUTE = 'assets/calibration/dual_rebot/support_measurement/route_20261122.json'
ROUTE_SHA256 = '04d59270fe931748f3428054d5cf50da28766a8f6bcf94336bf68d426065276e'
POSES = ('middle', 'bent', 'raised')
SWEEP_SECONDS = 60.


class Program:
    def __init__(self, reference, points, bounds, *, pose):
        self.pose = pose
        self.points = np.asarray([reference, *points], dtype=float)
        self.bounds = np.asarray(bounds, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 7 or len(self.points)<2
                or not np.isfinite(self.points).all() or self.bounds.shape != (7,2)
                or not np.isfinite(self.bounds).all()):
            raise CommandRejected('Invalid support route')
        self.target = self.points[-1].copy()
        check = [*self.points]
        for axis in (1,2):
            for delta in (-3.,3.):
                q=self.target.copy();q[axis]+=delta;check.append(q)
        if np.any(np.asarray(check)<self.bounds[:,0]) or np.any(np.asarray(check)>self.bounds[:,1]):
            raise CommandRejected('Support route/sweeps exceed registered physical limits')
        delta=np.max(np.abs(np.diff(self.points,axis=0)),axis=1)
        # Cubic smoothstep: max speed 3 deg/s, max acceleration 6 deg/s².
        self.times=np.maximum.reduce([np.ones_like(delta), .5*delta, np.sqrt(delta)])
        self.ends=np.cumsum(self.times)

    @property
    def route_seconds(self):return float(self.ends[-1])

    def route(self, age):
        if not math.isfinite(age) or age<0:raise CommandRejected('Invalid support route clock')
        if age>=self.route_seconds:return self.target.copy()
        i=int(np.searchsorted(self.ends,age,side='right'))
        start=0. if i==0 else self.ends[i-1]
        return self.points[i]+(self.points[i+1]-self.points[i])*smooth((age-start)/self.times[i])

    def sweep(self, age):
        if not math.isfinite(age) or not 0<=age<=SWEEP_SECONDS:
            raise CommandRejected('Invalid support sweep clock')
        axis=min(int(age//30),1)+1;u=min(age-(axis-1)*30,30.)
        q=self.target.copy()
        for start,end,a,b in ((0,5,0,-3),(5,15,-3,3),(15,25,3,-3),(25,30,-3,0)):
            if u<=end:
                q[axis]+=a+(b-a)*smooth((u-start)/(end-start))
                direction=1 if 5.5<u<14.5 else -1 if 15.5<u<24.5 else 0
                return q,axis,direction

    def plan(self, *, execute=False):
        return dict(execute=execute,stage='support-measurement',pose=self.pose,main_arm_only=True,
            target_physical_deg=self.target.tolist(),route_seconds=self.route_seconds,
            recorded_approach_seconds=36.,sweep_seconds=SWEEP_SECONDS,
            axes=['shoulder_lift','elbow_flex'],sweep_amplitude_deg=3.,
            position_kp=list(KP),position_kd=list(KD),feedforward_nm=[0.]*6,
            route_speed_deg_s=3.,route_acceleration_deg_s2=6.,
            tracking_guard_deg=5.,measured_speed_guard_deg_s=8.,
            contact_clearance_ack_required=True,contact_clearance_verified=False,
            automatic_gravity_fit=False,production_gate_changed=False,
            route_resource=ROUTE,route_sha256=ROUTE_SHA256,
            exit='monitored hold; explicit hands-off home acknowledgement')


def load(pose, *, root=PROJECT_ROOT):
    from .load_hold import load_plan
    from .registered_arm import registration,joint_limits
    if pose not in POSES:raise CommandRejected('Unknown support pose')
    blob=(root/ROUTE).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=ROUTE_SHA256:raise CommandRejected('Support route checksum changed')
    data=json.loads(blob);arm=registration('leader',root=root);ref=load_plan(root)
    model=json.loads((root/'configs/hardware/rebot_gravity_reference.json').read_text())
    if (data['schema']!='evo-rlt.support-pose-route.v1'
            or data['motor_identities']!=arm['motor_identities']
            or data['calibration_sha256']!=arm['calibration_sha256']
            or data['zero_reference_sha256']!=ref['zero_reference_sha256']
            or data['urdf_sha256']!=model['urdf_sha256']):
        raise CommandRejected('Support route identity/zero/model binding changed')
    points=[p['physical_deg'] for p in data['points'][:data['poses'][pose]+1]]
    return Program(ref['reference'],points,[joint_limits(arm)[j] for j in JOINTS],pose=pose)


def review(rows, *, complete, clearance_confirmed, fault):
    """Matched-angle opposite-motion PD estimates, not a production calibration."""
    output={}
    for axis in (1,2):
        part=[r for r in rows if r.get('support_axis')==axis and r.get('support_direction')
              and .25<=r['support_direction']*r['encoder_velocity_deg_s'][axis]<=3.]
        groups={d:[r for r in part if r['support_direction']==d] for d in (1,-1)}
        pairs=[]
        coverage=all(len(g)>=25 and np.ptp([r['physical_deg'][axis] for r in g])>=4. for g in groups.values())
        if coverage:
            low=max(min(r['physical_deg'][axis] for r in g) for g in groups.values())
            high=min(max(r['physical_deg'][axis] for r in g) for g in groups.values())
            for center in np.arange(math.ceil(low*2)/2,high,.5):
                sides=[[r for r in groups[d] if abs(r['physical_deg'][axis]-center)<.25] for d in (1,-1)]
                if any(len(g)<3 for g in sides):continue
                # Other loaded coordinates must match too; cannot compare two
                # equal shoulder angles with different elbow/wrist poses.
                med=[np.median([r['physical_deg'] for r in g],axis=0) for g in sides]
                if np.max(np.abs(med[0]-med[1]))>.5:continue
                pd=[float(np.median([KP[axis]*np.deg2rad(r['target_physical_deg'][axis]-r['physical_deg'][axis])
                     -KD[axis]*np.deg2rad(r['encoder_velocity_deg_s'][axis]) for r in g])) for g in sides]
                reported=[float(np.median([r['reported_torque_nm'][axis] for r in g])) for g in sides]
                model=[float(np.median([r['native_gravity_prediction_nm'][axis] for r in g])) for g in sides]
                pairs.append(dict(angle_deg=float(center),pd_gravity_nm=sum(pd)/2,
                    model_gravity_nm=sum(model)/2,residual_nm=(sum(pd)-sum(model))/2,
                    friction_nm=(pd[0]-pd[1])/2,reported_minus_pd_nm=(np.asarray(reported)-pd).tolist()))
        consistent=bool(pairs) and max(abs(x) for p in pairs for x in p['reported_minus_pd_nm'])<=.6
        output[JOINTS[axis]]=dict(qualified=bool(coverage and len(pairs)>=5 and consistent),
            samples=len(part),matched_bins=pairs,reported_pd_consistent=consistent)
    return dict(mode='support-measurement',passed=None,fault=fault,complete=complete,
        contact_clearance_confirmed=clearance_confirmed,
        measurement_qualified=bool(complete and clearance_confirmed and not fault
            and all(x['qualified'] for x in output.values())),axes=output,
        calibration_written=False,gravity_reference_verified=False,training_eligible=False)
