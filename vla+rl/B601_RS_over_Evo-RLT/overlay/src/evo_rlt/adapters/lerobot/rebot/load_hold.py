"""Bounded native-position hold at the operator-recorded leader pose.

No gravity fit, manual mode, zero write or gain change. Read-only planning uses
project-owned recorded rounds and verifies the active encoder-zero/device bind.
"""

from .feedback import TEMPERATURE_LIMIT_C
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .access import PROJECT_ROOT
from .joints import JOINTS
from .lifecycle import CommandRejected
from .position_probe import KP,KD

DURATION_S=158.
HOLD_START=70.
HOLD_END=90.
TRACKING_DEG=(2.,2.,3.5,3.,2.,2.)
SPEED_DEG_S=(3.,2.,2.,2.,3.,2.)
# Temporary commissioning admission requested by the operator.  This affects
# only the recorded-pose result, not the tighter runtime tracking/speed guards.
POSE_ERROR_DEG=5.


def inside(root,relative):
    p=Path(relative)
    if p.is_absolute():raise CommandRejected('Recorded pose resources must be project relative')
    p=(root/p).resolve()
    if not p.is_relative_to(root):raise CommandRejected('Recorded pose resource escapes project')
    return p


@lru_cache(maxsize=2)
def load_plan(root=PROJECT_ROOT, *, strict=True):
    from .registered_arm import registration,joint_limits
    root=Path(root).resolve()
    selection=json.loads((root/'configs/hardware/rebot_test_pose.json').read_text())
    if selection.get('schema')!='evo-rlt.rebot-test-pose-selection.v1' or selection.get('selected_role')!='leader':
        raise CommandRejected('Wrong selected test-pose identity')
    path=inside(root,selection['selected_pose']);data=json.loads(path.read_text())
    if data.get('schema')!='evo-rlt.rebot-test-pose.v1' or data.get('role')!='leader' or data.get('joint_order')!=list(JOINTS):
        raise CommandRejected('Wrong recorded pose schema/role/order')
    binding=data['binding'];arm=registration('leader',root=root)
    zero=inside(root,binding['zero_reference'])
    if (hashlib.sha256(zero.read_bytes()).hexdigest()!=binding['zero_reference_sha256']
            or binding['calibration_sha256']!=arm['calibration_sha256']
            or binding['motor_identities']!=arm['motor_identities']):
        raise CommandRejected('Recorded pose device/calibration/zero binding changed')
    capture=(path.parent/data['capture']).resolve()
    if not capture.is_relative_to(root) or hashlib.sha256(capture.read_bytes()).hexdigest()!=data['capture_sha256']:
        raise CommandRejected('Recorded trajectory checksum/path changed')
    rows=json.loads(capture.read_text())['roles']['leader']['samples'];index=data['selection']['sample_index']
    reference=np.asarray(data['physical_deg'],dtype=float)
    if reference.shape!=(7,) or not np.isfinite(reference).all() or not np.array_equal(reference,rows[index]['physical_deg']):
        raise CommandRejected('Reference must be one complete recorded seven-joint round')
    # The first rising round after the elbow has opened 5deg is a low
    # intermediate point; avoid replaying the earlier unsupported wrist dip.
    choices=[r for r in rows[:index] if r['physical_deg'][2]>=5.]
    if not choices:raise CommandRejected('No measured approach point in the demonstration')
    intermediate=np.asarray(choices[0]['physical_deg'],dtype=float)
    limits=np.asarray([joint_limits(arm)[j] for j in JOINTS])
    violations=[]
    for route,q in (('zero',np.zeros(7)),('intermediate',intermediate),('reference',reference)):
        if q.shape!=(7,) or not np.isfinite(q).all():
            raise CommandRejected('Recorded route contains an invalid seven-joint round')
        for i in np.flatnonzero((q<limits[:,0]) | (q>limits[:,1])):
            violations.append(dict(route=route,joint=JOINTS[i],measured_deg=float(q[i]),
                lower_deg=float(limits[i,0]),upper_deg=float(limits[i,1])))
    blockers=[]
    if violations:
        detail='; '.join(f"{v['route']}.{v['joint']}={v['measured_deg']:.6f}deg outside "
                        f"[{v['lower_deg']:.3f}, {v['upper_deg']:.3f}]deg" for v in violations)
        blockers.append('Selected full seven-joint demonstration is incompatible with the current shared follower limits: '+detail+
            '; recapture one complete seven-joint round under the current limits; axis splicing and implicit clipping are forbidden')
        if strict:raise CommandRejected(blockers[0])
    if np.max(np.abs(intermediate))>6. or not 5.<reference[2]<20.:
        raise CommandRejected('Recorded low-position envelope changed; review route')
    return dict(source=selection['selected_pose'],reference=reference.tolist(),intermediate=intermediate.tolist(),
                zero_reference_sha256=binding['zero_reference_sha256'],capture_sha256=data['capture_sha256'],
                compatible_with_shared_limits=not violations,limit_violations=violations,execution_blockers=blockers)


def recipe(t):
    if not math.isfinite(t) or not 0<=t<=DURATION_S:raise CommandRejected('Recorded hold duration exceeded')
    data=load_plan();a=np.array(data['intermediate']);b=np.array(data['reference']);z=np.zeros(7)
    blend=lambda x:(1.-math.cos(math.pi*x))/2.
    if t<25:q=z+(a-z)*blend(t/25);phase='load_approach_intermediate'
    elif t<65:q=a+(b-a)*blend((t-25)/40);phase='load_approach_reference'
    elif t<70:q=b;phase='load_settle'
    elif t<90:q=b;phase='load_hold'
    elif t<130:q=b+(a-b)*blend((t-90)/40);phase='load_return_intermediate'
    elif t<155:q=a+(z-a)*blend((t-130)/25);phase='load_return_zero'
    else:q=z;phase='load_finish'
    return q,None,0.,phase


def validate_target(q):
    q=np.asarray(q,dtype=float);data=load_plan();a=np.array(data['intermediate']);b=np.array(data['reference']);z=np.zeros(7)
    if q.shape!=(7,) or not np.isfinite(q).all():raise CommandRejected('Invalid recorded hold target')
    for start,end in ((z,a),(a,b)):
        delta=end-start;i=int(np.argmax(np.abs(delta)));fraction=(q[i]-start[i])/delta[i]
        if -1e-9<=fraction<=1+1e-9 and np.allclose(q,start+fraction*delta,atol=1e-8,rtol=0):return
    raise CommandRejected('Target left the two recorded, bounded path segments')


def plan(*,execute=False):
    data=load_plan(strict=False)
    if execute and data['execution_blockers']:
        raise CommandRejected(data['execution_blockers'][0])
    a=np.array(data['intermediate']);b=np.array(data['reference'])
    peak_speed=max(float(np.max(np.abs(a)))*math.pi/50,float(np.max(np.abs(b-a)))*math.pi/80)
    return dict(execute=execute,execute_allowed=not data['execution_blockers'],
        execution_blockers=data['execution_blockers'],limit_violations=data['limit_violations'],
        stage='load-hold',duration_s=DURATION_S,pose_source=data['source'],
        leader_reference_deg=data['reference'],leader_intermediate_deg=data['intermediate'],follower_target_deg=[0.]*7,
        position_kp=list(KP),position_kd=list(KD),feedforward_caps_nm=[0.]*6,gravity_compensation=False,
        hold_window_s=[HOLD_START,HOLD_END],peak_target_speed_deg_s=peak_speed,
        stop=dict(tracking_error_deg=list(TRACKING_DEG),encoder_speed_deg_s=list(SPEED_DEG_S),temperature_c=TEMPERATURE_LIMIT_C),
        assessment=dict(pose_error_deg=POSE_ERROR_DEG,stationary_peak_to_peak_deg=.2,window_s=10.),
        exit='existing verified native home on both arms before disable',contact_clearance_verified=False)


def effect_result(rows):
    data=load_plan();ref=np.array(data['reference']);held=[r for r in rows if HOLD_END-10.<=r['elapsed_s']<HOLD_END]
    if len(held)<100 or held[-1]['elapsed_s']-held[0]['elapsed_s']<9.:
        return dict(load_hold=dict(passed=False,reason='Missing continuous ten-second reference hold'))
    times=np.array([r['elapsed_s'] for r in held])
    if np.any(np.diff(times)<=0) or np.max(np.diff(times))>.2:
        return dict(load_hold=dict(passed=False,reason='Stale/discontinuous hold observations'))
    q=np.array([r['physical_deg'] for r in held]);error=q-ref;spread=np.ptp(q,axis=0)
    mean_error=np.mean(error,axis=0);max_error=np.max(np.abs(error),axis=0)
    at_pose=bool(np.all(max_error[:6]<=POSE_ERROR_DEG) and max_error[6]<=.5)
    stationary=bool(np.all(spread[:6]<=.2) and spread[6]<=.5)
    return dict(load_hold=dict(passed=at_pose and stationary,at_demonstrated_pose=at_pose,stationary=stationary,
        samples=len(held),duration_s=float(times[-1]-times[0]),reference_deg=ref.tolist(),
        measured_mean_deg=np.mean(q,axis=0).tolist(),mean_error_deg=mean_error.tolist(),
        max_abs_error_deg=max_error.tolist(),peak_to_peak_deg=spread.tolist(),
        mean_native_torque_nm=np.mean([r['native_reported_torque_nm'] for r in held],axis=0).tolist(),
        motor_state_proves_contact_free=False,gravity_or_release_hover_accepted=False))
