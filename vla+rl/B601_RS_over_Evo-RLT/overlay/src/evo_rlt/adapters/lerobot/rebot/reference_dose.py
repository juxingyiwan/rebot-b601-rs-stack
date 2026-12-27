"""Local, bounded feedforward experiment at the recorded reference pose.

Keeps all native position gains. Unverified model coordinates are a bounded
hypothesis; no frame, zero, calibration, manual profile or hardware register is
written. Fresh same-run PD evidence constrains every added feedforward dose.
"""
import math
import numpy as np
from . import load_hold
from .position_probe import KP,KD
from .lifecycle import CommandRejected

ACTIVE=(1,2,3)
NAMES=('shoulder','elbow','wrist')
CAPS=np.array([0.,.8,4.,1.2,0.,0.])
# Temporary commissioning acceptance requested by the operator. Runtime
# tracking, dose-improvement, overshoot and health guards remain unchanged.
POSE_ERROR_DEG=5.
BASELINE_START=35.
BASELINE_END=38.
COMBINED_START=51.
COMBINED_END=56.
RETURN_START=61.
DURATION_S=96.
from .feedback import TEMPERATURE_LIMIT_C,check_temperatures
SCHEDULE=[]
for axis,name in zip(ACTIVE,NAMES):
    for ramp,held,end,dose,label in ((38.,39.,41.,.05,'05'),(41.,42.,44.,.10,'10'),
            (44.,46.,49.,.25,'25'),(49.,51.,56.,.50,'50')):
        SCHEDULE.append(dict(axis=axis,name=name,dose=dose,ramp_start=ramp,
            hold_start=held,hold_end=end,label='dose_'+name+'_'+label))


def require_shared_temperature(reports):
    for role,report in reports.items():
        check_temperatures({str(i):x['temperature_c'] for i,x in report['samples'][-1].items()})


def recipe(t):
    if not math.isfinite(t) or not 0<=t<=DURATION_S:raise CommandRejected('Reference dose duration exceeded')
    # Same demonstrated line segments; zero speed at joins and <0.7deg/s.
    # Reduce time under load after the observed thermal pretrip.
    if t<12:return load_hold.recipe(t*25./12.)
    if t<32:return load_hold.recipe(25.+(t-12.)*40./20.)
    if t>=RETURN_START:
        if t<81:return load_hold.recipe(90.+(t-61.)*40./20.)
        if t<93:return load_hold.recipe(130.+(t-81.)*25./12.)
        return load_hold.recipe(155.+t-93.)
    q=np.array(load_hold.load_plan()['reference'])
    if t<BASELINE_END:return q,None,0.,'dose_baseline'
    smooth=lambda x:(1.-math.cos(math.pi*x))/2.
    before=0.
    for step in [x for x in SCHEDULE if x['axis']==ACTIVE[0]]:
        if step['ramp_start']<=t<step['hold_start']:
            a=(t-step['ramp_start'])/(step['hold_start']-step['ramp_start'])
            return q,'all',before+(step['dose']-before)*smooth(a),'ramp_'+step['label'].replace('shoulder','all')
        if step['hold_start']<=t<step['hold_end']:return q,'all',step['dose'],step['label'].replace('shoulder','all')
        before=step['dose']
    if t<59:return q,'all',.5*(1.-smooth((t-56.)/3.)),'combined_off'
    return q,None,0.,'combined_neutral'


def stable_window(rows,start,end,min_samples=20,min_duration=1.7):
    r=[x for x in rows if start<=x['elapsed_s']<end]
    if len(r)<min_samples or r[-1]['elapsed_s']-r[0]['elapsed_s']<min_duration:
        raise CommandRejected('Insufficient continuous dose plateau observations')
    times=np.array([x['elapsed_s'] for x in r]);q=np.array([x['physical_deg'] for x in r])
    if np.any(np.diff(times)<=0) or np.max(np.diff(times))>.2 or np.max(np.ptp(q[:,:6],axis=0))>.2:
        raise CommandRejected('Dose plateau is stale or not stationary')
    return r,q


class DoseState:
    def __init__(self):self.caps=None;self.baseline=None;self.checked=set();self.bad_since=None

    def observe(self,rows,elapsed,measured):
        if elapsed>=RETURN_START:return
        q=np.asarray(measured,dtype=float);ref=np.array(load_hold.load_plan()['reference'])
        if self.caps is None and elapsed>=BASELINE_END:
            r,positions=stable_window(rows,BASELINE_START,BASELINE_END,30,2.5)
            if any(np.any(np.asarray(x['feedforward_nm'])!=0) for x in r):
                raise CommandRejected('Dose baseline must have ZERO feedforward')
            effort=np.array([x['estimated_pd_hold_nm'] for x in r]);models=np.array([x['native_gravity_prediction_nm'] for x in r])
            pd=np.mean(effort,axis=0);g=np.mean(models,axis=0)
            for i in ACTIVE:
                ratio=pd[i]/g[i] if abs(g[i])>.05 else float('inf')
                if pd[i]<=.1 or not .5<=ratio<=1.5 or np.min(effort[:,i])<=.05:
                    raise CommandRejected('Local PD/model sign or load envelope inconsistent; reject feedforward')
            self.caps=np.zeros(6)
            for i in ACTIVE:self.caps[i]=min(CAPS[i],.5*float(np.min(effort[:,i])))
            self.baseline=dict(physical_mean_deg=np.mean(positions,axis=0).tolist(),
                mean_error_deg=(ref-np.mean(positions,axis=0)).tolist(),pd_position_effort_nm=pd.tolist(),
                model_hypothesis_nm=g.tolist(),derived_ff_caps_nm=self.caps.tolist())
        if self.baseline is None:return
        baseline_error=np.abs(np.array(self.baseline['mean_error_deg'])[:6])
        bad=bool(np.any(np.abs(ref[:6]-q[:6])>baseline_error+.15) or np.any(q[list(ACTIVE)]>ref[list(ACTIVE)]+.2))
        self.bad_since=(elapsed if self.bad_since is None else self.bad_since) if bad else None
        if self.bad_since is not None and elapsed-self.bad_since>=.3:
            raise CommandRejected('Feedforward worsened reference error or crossed target; request native home')
        for step in SCHEDULE:
            label=step['label']
            if elapsed<step['hold_end'] or label in self.checked:continue
            r,positions=stable_window(rows,step['hold_end']-2.,step['hold_end'])
            axis=step['axis'];before=baseline_error[axis]
            after=float(abs(ref[axis]-np.mean(positions[:,axis])));improvement=before-after
            ff=float(np.mean([x['feedforward_nm'][axis] for x in r]))
            expected=math.degrees(abs(ff)/KP[axis])
            required=max(.03,.2*expected) if step['dose']>=.25 else -.08
            if improvement<required:
                raise CommandRejected('Dose did not improve local holding error; reject next increment: '+label)
            self.checked.add(label)

    def feedforward(self,model,axis,fraction):
        result=np.zeros(6)
        if axis is None or fraction==0:return result
        if self.caps is None:raise CommandRejected('No qualified same-run baseline before feedforward')
        for i in (ACTIVE if axis=='all' else (axis,)):
            if i not in ACTIVE or model[i]<=0:raise CommandRejected('Wrong dose axis/direction')
            result[i]=min(float(model[i])*fraction,float(self.caps[i]))
        if np.any(result>CAPS) or np.any(result<0):raise CommandRejected('Feedforward exceeded fixed software caps')
        return result


def plan(*,execute=False):
    p=load_hold.plan(execute=execute);p.update(stage='reference-dose',duration_s=DURATION_S,
        gravity_compensation='bounded unverified local model hypothesis; position stiffness retained',
        feedforward_caps_nm=CAPS.tolist(),same_run_pd_fraction_cap=.5,
        baseline_window_s=[BASELINE_START,BASELINE_END],dose_fractions=[.05,.10,.25,.50],
        dose_axes=list(ACTIVE),simultaneous_axes=True,combined_window_s=[COMBINED_START,COMBINED_END],
        temperature_limit_source='shared follower feedback guard',
        total_torque_clamp_verified=False,gravity_reference_verified=False)
    data=load_hold.load_plan();a=np.array(data['intermediate']);b=np.array(data['reference'])
    p['peak_target_speed_deg_s']=max(float(np.max(np.abs(a)))*math.pi/24.,float(np.max(np.abs(b-a)))*math.pi/40.)
    p['assessment']['pose_error_deg']=POSE_ERROR_DEG
    p['assessment']['window_s']=4.
    p.pop('hold_window_s',None)
    return p


def effect_result(rows):
    try:
        state=DoseState();ref=np.array(load_hold.load_plan()['reference'])
        # Use complete logged observations to reproduce the fresh baseline and
        # all incremental gates, independently of the online state object.
        state.observe(rows,COMBINED_END,ref)
        result={}
        baseline=np.array(state.baseline['mean_error_deg'])
        for axis,name in zip(ACTIVE,NAMES):
            steps=[]
            for step in [x for x in SCHEDULE if x['axis']==axis]:
                r,q=stable_window(rows,step['hold_end']-2.,step['hold_end'])
                error=float(abs(ref[axis]-np.mean(q[:,axis])))
                steps.append(dict(fraction=step['dose'],absolute_error_deg=error,
                    improvement_deg=float(abs(baseline[axis])-error),
                    mean_ff_nm=float(np.mean([x['feedforward_nm'][axis] for x in r]))))
            result[name]=dict(passed=True,baseline_error_deg=float(baseline[axis]),doses=steps)
        r,q=stable_window(rows,COMBINED_END-4.,COMBINED_END,50,3.5)
        errors=q-ref;max_error=np.max(np.abs(errors),axis=0)
        result['combined']=dict(passed=bool(np.all(max_error[:6]<=POSE_ERROR_DEG) and max_error[6]<=.5),
            baseline=state.baseline,reference_deg=ref.tolist(),measured_mean_deg=np.mean(q,axis=0).tolist(),
            mean_error_deg=np.mean(errors,axis=0).tolist(),max_abs_error_deg=max_error.tolist(),
            peak_to_peak_deg=np.ptp(q,axis=0).tolist(),
            mean_ff_nm=np.mean([x['feedforward_nm'] for x in r],axis=0).tolist(),
            contact_clearance_verified=False,gravity_calibrated=False,manual_release_hover_accepted=False)
        return result
    except (CommandRejected,KeyError,ValueError) as exc:
        return dict(reference_dose=dict(passed=False,reason=str(exc)))
