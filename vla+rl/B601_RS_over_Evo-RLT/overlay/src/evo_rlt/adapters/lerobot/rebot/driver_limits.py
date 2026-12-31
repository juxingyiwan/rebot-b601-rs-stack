"""One follower-derived driver contract for both roles, including homing.

Register evidence is not certification of firmware enforcement in MIT mode.
The packet guard estimates P+D+FF using native state; it never changes commands.
"""
import json,math,struct,time
from pathlib import Path
import numpy as np
from .joints import JOINTS

PROJECT_ROOT=Path(__file__).resolve().parents[5]
PATH=PROJECT_ROOT/'configs/hardware/rebot_driver_limits.json'
ENCODER_POSITION_HALF_STEP_DEG=720./65535.


def normalize_measured_boundary(physical, limits):
    """Map only a one-code encoder boundary overshoot onto the real limit.

    Type-2 position feedback spans 720 degrees over 65535 intervals, so exact
    zero is represented by either side of a half-step.  This is deliberately
    not a general command clip: values farther outside remain unchanged and
    are rejected by the caller.
    """
    measured=np.asarray(physical,dtype=float).copy()
    bounds=np.asarray(limits,dtype=float)
    if (measured.shape!=(7,) or bounds.shape!=(7,2)
            or not np.isfinite(measured).all() or not np.isfinite(bounds).all()):
        raise ValueError('Invalid measured pose or driver limits')
    epsilon=1e-9
    low=(measured<bounds[:,0]) & (measured>=bounds[:,0]-ENCODER_POSITION_HALF_STEP_DEG-epsilon)
    high=(measured>bounds[:,1]) & (measured<=bounds[:,1]+ENCODER_POSITION_HALF_STEP_DEG+epsilon)
    measured[low]=bounds[low,0]
    measured[high]=bounds[high,1]
    return measured

def load():
    p=json.loads(PATH.read_text())
    if p.get('schema')!='evo-rlt.shared-rebot-driver-limits.v1':raise RuntimeError('Invalid shared Rebot driver limits')
    for name in ('joint_limits_deg','firmware_limit_torque_nm','firmware_limit_cur_a'):
        if set(p[name])!=set(JOINTS):raise RuntimeError('Incomplete shared Rebot driver limits')
    for bounds in p['joint_limits_deg'].values():
        if len(bounds)!=2 or not all(math.isfinite(x) for x in bounds) or not bounds[0]<bounds[1]:raise RuntimeError('Invalid common joint range')
    for name in ('firmware_limit_torque_nm','firmware_limit_cur_a'):
        if not all(math.isfinite(x) and x>0 for x in p[name].values()):raise RuntimeError('Invalid common motor limit')
    if not math.isfinite(p['temperature_limit_c']) or p['temperature_limit_c']<=0:raise RuntimeError('Invalid common temperature limit')
    if (not 0<p['calibration_start_temperature_c']<=p['recording_ready_temperature_c']
            <p['startup_temperature_upper_exclusive_c']==p['automatic_home_temperature_c']<p['temperature_limit_c']):
        raise RuntimeError('Invalid common temperature return/disable thresholds')
    return p

def apply(config):
    p=load()
    config.gripper_mit_torque_limit=p['gripper_mit_torque_limit_nm']
    config.gripper_mit_hold_torque_limit=p['gripper_mit_hold_torque_limit_nm']
    for name,value in p['native_temperature_thresholds_c'].items():setattr(config,name,value)
    return p

def validate_mit(policy,joint,inner,args,kwargs):
    from .lifecycle import CommandRejected
    if joint not in JOINTS or kwargs or len(args)!=5:raise CommandRejected('Unrecognized shared-limit MIT packet')
    position,velocity,kp,kd,ff=map(float,args)
    if not all(math.isfinite(x) for x in (position,velocity,kp,kd,ff)) or min(kp,kd)<0:raise CommandRejected('Invalid shared-limit MIT values')
    state=inner.get_state()
    if state is None or not all(math.isfinite(x) for x in (state.pos,state.vel)):raise CommandRejected('Missing native state for common torque guard')
    estimated=kp*(position-state.pos)+kd*(velocity-state.vel)+ff
    bound=policy['firmware_limit_torque_nm'][joint]
    if abs(ff)>bound or abs(estimated)>bound:
        raise CommandRejected(f'{joint}: estimated P+D+FF {estimated:.6g} Nm exceeds common follower limit {bound:g} Nm')
    return estimated

def read_parameters(channel):
    from .disabled_startup import StartupTelemetry,validate_disabled
    class Query(StartupTelemetry):
        def _send(self,k,mid,data):
            if not ((k==17 and int.from_bytes(data[:2],'little') in (0x700b,0x7018,0x701c)) or
                    (k==24 and data==bytes([1,2,3,4,5,6,1,0]))):raise RuntimeError('Shared limit inspection is read-only')
            return super()._send(k,mid,data)
    q=Query(channel)
    try:
        validate_disabled(q.sample(),allow_latched=True)
        result={}
        for mid,joint in enumerate(JOINTS,1):
            result[joint]={}
            for index,name in ((0x700b,'limit_torque'),(0x7018,'limit_cur')):
                started=time.time();q._send(17,mid,struct.pack('<HHf',index,0,0.));end=time.monotonic()+.2
                while time.monotonic()<end:
                    m=q.bus.recv(timeout=.005)
                    if m is None:continue
                    if m.is_error_frame:raise RuntimeError('CAN error reading shared motor limits')
                    aid=m.arbitration_id;d=bytes(m.data)
                    if not (m.is_rx and m.is_extended_id and not m.is_remote_frame and len(d)==8 and
                            ((aid>>24)&31)==17 and ((aid>>8)&255)==mid and (aid&255)==253 and
                            started<=m.timestamp<=time.time()+.02 and int.from_bytes(d[:2],'little')==index):continue
                    value=struct.unpack('<f',d[4:])[0]
                    if (aid>>16)&255 or not math.isfinite(value) or value<=0:raise RuntimeError('Invalid shared motor-limit readback')
                    result[joint][name]=value;break
                else:raise RuntimeError(f'{joint}: missing {name} readback')
        return result
    finally:q.close()

def verify_live(config,*,event=None):
    p=load();actual=read_parameters(config.port)
    if set(actual)!=set(JOINTS) or any(set(v)!={'limit_torque','limit_cur'} for v in actual.values()):raise RuntimeError('Incomplete common motor-limit readback')
    for joint,row in actual.items():
        for name,key in (('limit_torque','firmware_limit_torque_nm'),('limit_cur','firmware_limit_cur_a')):
            if abs(row[name]-p[key][joint])>1e-5:raise RuntimeError(f'{joint}: {name} differs from shared follower baseline; no automatic write')
    if event:event('shared_driver_limits_verified',interface=config.port,parameters=actual)
    return actual
