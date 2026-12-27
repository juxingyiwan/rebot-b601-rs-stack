"""Offline descriptive fits of settled target/encoder pairs; never changes control."""
import json
from pathlib import Path
import numpy as np


def fit_response(target,actual):
    x=np.asarray(target,dtype=float);y=np.asarray(actual,dtype=float)
    if x.shape!=y.shape or x.ndim!=1 or not np.isfinite([x,y]).all():
        raise ValueError('Expected finite paired observations')
    if len(x)<4 or np.ptp(x)<8. or len(np.unique(np.round(x)))<4:
        return dict(classification='insufficient',points=len(x),reason='Need four distinct settled levels spanning at least eight degrees')
    def fit(kind,a,b):
        if kind=='fixed':return np.array([1.,np.mean(b-a)])
        if kind=='proportional':return np.array([np.dot(a,b)/np.dot(a,a),0.])
        return np.linalg.lstsq(np.column_stack([a,np.ones(len(a))]),b,rcond=None)[0]
    models={}
    for kind in ('fixed','proportional','affine'):
        coef=fit(kind,x,y);residual=[]
        for i in range(len(x)):
            keep=np.arange(len(x))!=i;a,b=fit(kind,x[keep],y[keep]);residual.append(a*x[i]+b-y[i])
        models[kind]=dict(slope=float(coef[0]),intercept_deg=float(coef[1]),
            leave_one_level_out_rmse_deg=float(np.sqrt(np.mean(np.square(residual)))))
    error={k:v['leave_one_level_out_rmse_deg'] for k,v in models.items()}
    if np.max(np.abs(x-y))<.1:label='negligible'
    elif error['affine']<.5 and error['affine']+.1<.5*min(error['fixed'],error['proportional']):label='mixed'
    elif error['fixed']<.5 and error['fixed']+.1<.5*error['proportional']:label='fixed_dominant'
    elif error['proportional']<.5 and error['proportional']+.1<.5*error['fixed']:label='proportional_dominant'
    else:label='inconclusive'
    return dict(classification=label,points=len(x),span_deg=float(np.ptp(x)),models=models,
        limitation='Descriptive over sampled poses only; gravity, friction, contact and other-joint changes are not isolated')


def analyze(directory):
    rows=[json.loads(line) for line in (Path(directory)/'events.jsonl').read_text().splitlines()]
    samples=[r for r in rows if r.get('event')=='handoff_sample' and r.get('phase') in
        ('hand_follow','release_observation','position_hold','captured_hold') and 'commanded_physical_deg' in r]
    levels=[];window=[]
    for r in samples:
        if window and r['time']-window[-1]['time']>.2:window=[]
        window.append(r)
        while window and r['time']-window[0]['time']>2.5:window.pop(0)
        if len(window)<10 or r['time']-window[0]['time']<2.:continue
        cmd=np.array([v['commanded_physical_deg']['follower'][:6] for v in window])
        measured=np.array([v['physical_deg']['follower'][:6] for v in window])
        if np.max(np.ptp(cmd,axis=0))>.2 or np.max(np.ptp(measured,axis=0))>.2:continue
        target=np.median(cmd,axis=0);actual=np.median(measured,axis=0)
        if levels and np.max(np.abs(target-np.array(levels[-1]['target_deg'])))<1.:continue
        levels.append(dict(time=r['time'],target_deg=target.tolist(),actual_deg=actual.tolist()))
    fits={str(i+1):fit_response([v['target_deg'][i] for v in levels],[v['actual_deg'][i] for v in levels]) for i in range(6)}
    return dict(settled_levels=levels,joints=fits,contact_status='Not inferable from encoders; exclude supported/contact points in final interpretation')
