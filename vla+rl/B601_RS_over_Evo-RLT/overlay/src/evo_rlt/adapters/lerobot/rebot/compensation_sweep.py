"""Paired PD sweeps and admission of a full-feedforward position-held test.

No motor is constructed here. Friction is separated by comparing measured
movement in both directions; stationary/no-response data cannot approve a model.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .joints import JOINTS
from .lifecycle import CommandRejected
from .position_probe import KP,KD

DURATION_S=130.
BASELINE_DURATION_S=32.
ANCHOR=np.array([0.,.5,.5,0.,0.,0.,0.])
CAPS=np.array([2.,9.,9.,3.5,2.,2.])


def smooth(x):return (1.-math.cos(math.pi*float(np.clip(x,0.,1.))))/2.


def baseline_recipe(t):
    """Collect all three native-PD baselines without applying model torque."""
    if not math.isfinite(t) or not 0<=t<=BASELINE_DURATION_S:
        raise CommandRejected('Baseline diagnostic exceeded its fixed duration')
    if t<6:return ANCHOR*smooth(t/6),None,0.,'approach'
    for axis,start in ((1,6.),(2,12.),(3,18.)):
        if start<=t<start+6:
            q=ANCHOR.copy();x=(t-start)/6
            q[axis]+=.5*smooth(2*min(x,1-x))
            return q,None,0.,f'j{axis+1}_baseline'
    if t<30:return ANCHOR*(1.-smooth((t-24)/6)),None,0.,'return'
    return np.zeros(7),None,0.,'finish'


def recipe(t):
    if not math.isfinite(t) or not 0<=t<=DURATION_S:
        raise CommandRejected('Full compensation sweep exceeded its fixed duration')
    if t<6:return ANCHOR*smooth(t/6),None,0.,'approach'
    for axis,start in ((1,6.),(2,38.),(3,70.)):
        if start<=t<start+32:
            x=t-start;q=ANCHOR.copy()
            intervals=((0,6,'baseline',0.,0.),(6,8,'ramp25',0.,.25),
                (8,14,'25',.25,.25),(14,16,'ramp50',.25,.5),
                (16,22,'50',.5,.5),(22,24,'ramp100',.5,1.),
                (24,30,'100',1.,1.),(30,32,'off',1.,0.))
            for a,b,name,lo,hi in intervals:
                if a<=x<b:
                    if name in ('baseline','25','50','100'):
                        q[axis]+=.5*smooth(2.*min((x-a)/6.,1.-(x-a)/6.))
                    fraction=lo+(hi-lo)*smooth((x-a)/(b-a))
                    return q,axis,fraction,f'j{axis+1}_{name}'
    if t<108:return ANCHOR.copy(),'all',smooth((t-102)/6),'all_ramp'
    if t<116:return ANCHOR.copy(),'all',1.,'all_hold'
    if t<122:return ANCHOR.copy(),'all',1.-smooth((t-116)/6),'all_off'
    if t<128:return ANCHOR*(1.-smooth((t-122)/6)),None,0.,'return'
    return np.zeros(7),None,0.,'finish'


def validate_target(q):
    if (np.any(q<0) or np.any(q>np.array([0.,1.,1.,.5,0.,0.,0.]))):
        raise CommandRejected('Full sweep target left the fixed low-pose envelope')


def validate_baseline(path, *, root=None):
    from .access import PROJECT_ROOT
    from .registered_arm import registration
    root=PROJECT_ROOT if root is None else Path(root)
    if path is None:raise CommandRejected('Full sweep requires an observed low-dose baseline')
    path=Path(path);path=(root/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to((root/'runs/rebot_acceptance').resolve()):
        raise CommandRejected('Low-dose evidence must be a project-owned acceptance run')
    f=path/'summary.json';summary=json.loads(f.read_text())
    if (summary.get('test')!='native gravity 5/10-percent A/B at unchanged position gains'
            or summary.get('error') is not None or summary.get('owner_errors')
            or summary.get('final_all_disabled') is not True
            or summary['plan']['position_kp']!=list(KP) or summary['plan']['position_kd']!=list(KD)):
        raise CommandRejected('Low-dose safety and original-gain evidence is incomplete')
    hashes={}
    for role in ('follower','leader'):
        outcome=summary['roles'][role]
        if not (outcome['completed'] and outcome['home_before_disable'] and outcome['owner_closed_ok'] and outcome['samples']>=400):
            raise CommandRejected('Low-dose owners did not complete verified shutdown')
        log=path/'owners'/(role+'.jsonl');rows=[json.loads(l) for l in log.read_text().splitlines()]
        hashes[role]=hashlib.sha256(log.read_bytes()).hexdigest()
        arm=registration(role,root=root)
        identities=[r for r in rows if r['event']=='arm_identity_verified']
        if len(identities)!=1 or identities[0]['calibration_sha256']!=arm['calibration_sha256']:
            raise CommandRejected('Low-dose calibration identity changed')
        for mid,uid in arm['motor_identities'].items():
            matches=[r for r in rows if r['event']=='identity_query_result' and r['motor_id']==int(mid)
                and r['status']=='received' and r['expected_uid']==uid and set(r['replies'])=={uid}]
            if len(matches)<2:raise CommandRejected('Low-dose motor identity evidence incomplete')
        if role=='leader':
            done=[r for r in rows if r['event']=='compensation_probe_complete']
            if len(done)!=1 or done[0]['wire_gains_verified']!=list(range(1,8)):
                raise CommandRejected('Low-dose wire gains were not verified')
            peak=done[0]['wire_peak_feedforward_nm']
            if not (.12<=peak['2']<=.202 and .6<=peak['3']<=.802):
                raise CommandRejected('Low-dose nonzero feedforward was not observed on CAN')
    if any(e['error_reduction_deg']<0 or e['plateau_peak_to_peak_deg']>.15 for e in summary['effects'].values()):
        raise CommandRejected('Low-dose compensation worsened error or stability')
    return dict(path=str(path.relative_to(root)),summary_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        owner_log_sha256=hashes,low_dose_performance_passed=summary['passed'],
        safety_and_nonnegative_response_verified=True)


def error_check(rows,phase,q,target,t,bad_since):
    if phase.startswith('j'):
        axis=int(phase[1])-1
        if phase.endswith('baseline'):return None
        axes=(axis,)
    elif phase.startswith('all_'):axes=range(6)
    else:return None
    worse=False
    for axis in axes:
        ref=[abs(r['target_physical_deg'][axis]-r['physical_deg'][axis]) for r in rows
             if r['phase']==f'j{axis+1}_baseline']
        if not ref and axis in (0,4,5):
            ref=[abs(r['target_physical_deg'][axis]-r['physical_deg'][axis]) for r in rows if r['phase'].endswith('_baseline')]
        if len(ref)<20:raise CommandRejected('Full sweep has no dynamic holding baseline')
        worse|=abs(target[axis]-q[axis])>max(ref)+.12
    if not worse:return None
    bad_since=t if bad_since is None else bad_since
    if t-bad_since>=.4:raise CommandRejected('Full compensation worsened the holding envelope')
    return bad_since


def paired(rows,axis):
    if len(rows)<50:return dict(valid=False,reason='Missing sweep samples')
    q=np.array([r['physical_deg'][axis] for r in rows])
    v=np.array([r['diagnostic_encoder_velocity_deg_s'][axis] for r in rows])
    effort=np.array([r['estimated_pd_hold_nm'][axis] for r in rows])-KD[axis]*np.deg2rad(v)
    up=effort[v>.05];down=effort[v<-.05]
    edge=max(3,len(q)//12)
    excursion=float(q.max()-max(q[:edge].mean(),q[-edge:].mean()))
    valid=len(up)>=5 and len(down)>=5 and excursion>=.08
    return dict(valid=bool(valid),samples=len(rows),up_samples=len(up),down_samples=len(down),
        measured_returning_excursion_deg=excursion,
        paired_pd_hold_nm=float((np.mean(up)+np.mean(down))/2) if len(up) and len(down) else None,
        model_gravity_nm=float(np.mean([r['native_gravity_prediction_nm'][axis] for r in rows])))


def effect_result(samples):
    result={}
    for axis in (1,2,3):
        before=paired([r for r in samples if r['phase']==f'j{axis+1}_baseline'],axis)
        full=paired([r for r in samples if r['phase']==f'j{axis+1}_100'],axis)
        ok=before['valid'] and full['valid'];detail={}
        if ok:
            bound=max(.3,.2*abs(before['model_gravity_nm']))
            model_error=abs(before['paired_pd_hold_nm']-before['model_gravity_nm'])
            reduction=abs(before['paired_pd_hold_nm'])-abs(full['paired_pd_hold_nm'])
            ok=model_error<=bound and abs(full['paired_pd_hold_nm'])<=bound and reduction>=KP[axis]*math.radians(.03)
            detail=dict(model_residual_bound_nm=bound,baseline_model_error_nm=model_error,
                        paired_effort_reduction_nm=reduction)
        result[JOINTS[axis]]=dict(passed=bool(ok),baseline=before,full=full,**detail)
    held=[r for r in samples if r['phase']=='all_hold' and r['elapsed_s']>=110]
    stable=len(held)>=50 and np.max(np.ptp([r['physical_deg'] for r in held],axis=0))<=.15
    result['combined_full_hold']=dict(passed=bool(stable),samples=len(held))
    return result


def baseline_result(samples):
    result={}
    for axis in (1,2,3):
        measure=paired([r for r in samples if r['phase']==f'j{axis+1}_baseline'],axis)
        detail={};ok=measure['valid']
        if ok:
            bound=max(.3,.2*abs(measure['model_gravity_nm']))
            residual=abs(measure['paired_pd_hold_nm']-measure['model_gravity_nm'])
            ok=residual<=bound
            detail=dict(model_residual_bound_nm=bound,baseline_model_error_nm=residual)
        result[JOINTS[axis]]=dict(passed=bool(ok),measurement=measure,**detail)
    return result


def progress_check(rows,t,checked):
    """Reject a bad baseline before raising dose, and finish one axis first."""
    for axis,start in ((1,6.),(2,38.),(3,70.)):
        key=(axis,'baseline')
        if t>=start+6. and key not in checked:
            baseline=paired([r for r in rows if r['phase']==f'j{axis+1}_baseline'],axis)
            if not baseline['valid']:
                raise CommandRejected(f'{JOINTS[axis]} lacks actual bidirectional baseline motion: {baseline}')
            bound=max(.3,.2*abs(baseline['model_gravity_nm']))
            if abs(baseline['paired_pd_hold_nm']-baseline['model_gravity_nm'])>bound:
                raise CommandRejected(f'Native gravity model disagrees with paired baseline before adding compensation: {JOINTS[axis]} {baseline}')
            checked.add(key)
        key=(axis,'full')
        if t>=start+32. and key not in checked:
            result=effect_result(rows)[JOINTS[axis]]
            if not result['passed']:
                raise CommandRejected(f'Full compensation rejected before advancing to another axis: {JOINTS[axis]} {result}')
            checked.add(key)
