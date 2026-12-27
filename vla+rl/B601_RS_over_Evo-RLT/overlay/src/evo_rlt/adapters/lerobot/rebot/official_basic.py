"""Supervised leader-only commissioning; no production profile/zero writes."""
import json
from pathlib import Path
import time
import numpy as np
from .lifecycle import CommandRejected
from .position_probe import KP, KD, preflight_pose
from .manual_control import COMPLIANT_KP, COMPLIANT_KD
from .manual_session import run
from .thermal_policy import START_UPPER_EXCLUSIVE_C,AUTO_HOME_C,DRIVER_DISABLE_C

# Official basic gains, with a separate tested lock state machine.
# Earlier 15/2.5 sessions had no confirmed hand pushes; no viscosity conclusion.
OFFICIAL_KP=COMPLIANT_KP
OFFICIAL_KD=COMPLIANT_KD
GRAVITY_SCALE=np.array([1.,.98,.98,1.,1.,1.])
FF_CAPS=np.array([2.,9.,9.,3.5,2.,2.])
SPEED_LIMIT_DEG_S=np.full(6,20.)
MANUAL_EXCURSION_DEG=np.array([8.,8.,8.,8.,8.,10.])
DURATION_S=900.

def manual_ff_caps(*,free=False):
    if not free:
        return FF_CAPS.copy()
    from .driver_limits import load
    from .joints import JOINTS
    limits=load()['firmware_limit_torque_nm']
    return np.asarray([limits[j] for j in JOINTS[:6]])


def plan(*,execute=False,free=False,deflection=False,light_drag=False):
    if deflection and not free:raise CommandRejected('Deflection guidance requires --free')
    if light_drag and not deflection:raise CommandRejected('Lighter guidance requires --deflection')
    from .load_hold import load_plan
    from .deflection_calibration import contract
    recorded=load_plan(strict=False)
    result=dict(execute=execute,stage='official-free' if free else 'official-basic',main_arm_only=True,
        recorded_pose=recorded['reference'],recorded_route=recorded['source'],
        control='encoder velocity LOCKED/FOLLOW; motor-local damping; bounded local paired gravity estimate',
        position_kp=OFFICIAL_KP.tolist(),position_kd=OFFICIAL_KD.tolist(),
        calibration='shoulder/elbow/wrist: +/-3deg target, 30 seconds each; actual bidirectional motion and matched-angle torque required',
        runtime_gravity_scale='matched-angle mean of opposite-direction PD-minus-damping estimates/model; no static one-point ratio',
        feedforward_caps_nm=FF_CAPS.tolist(),
        phases=['recorded approach','paired calibration','compliant ramp','capture check',
                'entry hold','wait for operator','push one','release one',
                'wait for operator','push two','release two','wait for explicit home'],
        operator='phase-bound acknowledgement; while waiting the control/health loop remains active',
        stop=dict(filtered_encoder_speed_deg_s=20.,raw_encoder_speed_deg_s=30.,
                  manual_excursion_deg=MANUAL_EXCURSION_DEG.tolist(),result_drift_tolerance_deg=5.),
        thermal=dict(start_max_c=START_UPPER_EXCLUSIVE_C,start_exclusive=True,warning_c=60.,
            healthy_capture_pretrip_c=AUTO_HOME_C,automatic_home=True,hard_trip_c=DRIVER_DISABLE_C),
        calibration_contract=contract(),
        manual_origin='fresh measured pose at entry to compliant hold, not nominal recorded target',
        exit='healthy software stop: continuous-torque capture and fault latch; explicit hands-off home acknowledgement required',
        writes_motor_parameters=False,writes_zero=False,production_gate_changed=False)
    if free:
        result.update(control='continuous bidirectional hand guidance, automatic follow/lock; operator selects direction and amplitude',
            feedforward_caps_nm=manual_ff_caps(free=True).tolist(),
            feedforward_caps_source='existing shared follower motor torque contract; diagnostic dose caps do not apply',
            phases=['recorded approach','gravity identification or verified reuse','compliant ramp','capture check',
                    'entry hold','wait for operator','free hand guidance','explicit supported home'],
            operator='one arm acknowledgement, then unrestricted repeated pushes/releases within hardware limits; home ends session',
            amplitude_test_limit_deg=None,gesture_timer_s=None,
            soft_speed_damping=dict(begin_deg_s=8.,full_deg_s=18.,maximum_kd=list(KD),
                note='positive native damping only; 20 filtered / 30 raw speed guards unchanged'),
            full_workspace_gravity_validated=False)
        result['stop'].pop('manual_excursion_deg')
        result.pop('manual_origin')
    if deflection:
        from .deflection_guide import (YIELD_NM,LIGHT_YIELD_NM,LIGHT_KD,
            LIGHT_DAMPING_BEGIN_DEG_S,LIGHT_DAMPING_FULL_DEG_S)
        from .deflection_calibration import contract
        result.update(control='experimental spring-deflection guidance; target retains position support',
            position_kp=list(KP),position_kd=list(KD),yield_torque_proxy_nm=YIELD_NM.tolist(),
            target_speed_limit_deg_s=12.,automatic_touch_detection=False,
            calibration_acceptance='local force error budget <=75% of yielding band; legacy scale-spread gate unchanged',
            runtime_gravity_scale='shoulder: native model (1.0), local ratio recorded only; elbow/wrist: paired local ratio; budgets use applied scales',
            calibration_contract=contract(),
            calibration_reuse='successful hands-off hardware/model/zero/control-parameter bound run; no pose/source-version/age expiry; recompute raw data and retain current-load/capture checks',
            limitation='Gravity error beyond the force-proxy band may still move the target; not full-workspace validated')
        result.pop('soft_speed_damping',None)
        result['deflection_profile']='lighter' if light_drag else 'standard'
        if light_drag:
            result.update(position_kd=LIGHT_KD.tolist(),yield_torque_proxy_nm=LIGHT_YIELD_NM.tolist(),
                soft_speed_damping=dict(begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S.tolist(),
                    full_deg_s=LIGHT_DAMPING_FULL_DEG_S.tolist(),minimum_kd=LIGHT_KD.tolist(),maximum_kd=list(KD),
                    note='native positive damping only; unchanged stiffness, target-speed and hardware guards'))
    return result

class OfficialWireAudit:
    def __init__(self,channel,*,free=False):
        from .compensation_probe import NativeWireAudit
        self.caps=manual_ff_caps(free=free)
        self.inner=NativeWireAudit(channel,caps=self.caps,driver_limits=free)
        self.seen=set();self.last={};self.peak_ff={}

    def check(self):
        for _ in range(128):
            message=self.inner.bus.recv(timeout=0)
            if message is None:break
            if message.is_error_frame:raise CommandRejected('CAN error in official-basic wire audit')
            if not message.is_extended_id or message.is_remote_frame:continue
            decoded=self.inner.decode(message.arbitration_id,bytes(message.data))
            if decoded is None:continue
            index=decoded['motor_id']-1
            if index<6:
                # RS uses 16-bit Kp: 0..5000 for large motors and 0..500 for
                # small motors (largest step ~0.0763). This passive tolerance
                # covers quantization; pre-send gain validation remains exact.
                if (not OFFICIAL_KP[index]-.15<=decoded['kp']<=KP[index]+.15
                        or not OFFICIAL_KD[index]-.03<=decoded['kd']<=KD[index]+.03
                        or abs(decoded['ff_nm'])>self.caps[index]+.003):
                    raise CommandRejected('Official-basic wire gains/feedforward outside envelope: '
                        +f'joint={index+1}, decoded={decoded}, kp_bounds={[float(OFFICIAL_KP[index]),float(KP[index])]}, '
                        +f'kd_bounds={[float(OFFICIAL_KD[index]),float(KD[index])]}, ff_cap={float(self.caps[index])}')
            elif abs(decoded['kp'])>.01 or abs(decoded['kd']-1.5)>.003:
                raise CommandRejected('Official-basic changed native gripper gains')
            self.seen.add(index+1);self.last[str(index+1)]=decoded
            self.peak_ff[str(index+1)]=max(self.peak_ff.get(str(index+1),0.),abs(decoded['ff_nm']))

    def close(self):
        self.inner.close()


def execute(directory, *, calibration_run=None,free=False,support_pose=None,deflection=False,light_drag=False,accept_current_zero_once=False):
    from .access import require_hardware_available
    from .maintenance import preflight
    from .registered_arm import registration
    from .lifecycle import make_follower
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    support=None
    if deflection and (not free or support_pose is not None):
        raise CommandRejected('Deflection guidance requires free manual mode, not support measurement')
    if light_drag and not deflection:raise CommandRejected('Lighter guidance requires --deflection')
    if support_pose is not None:
        from .support_probe import load
        if calibration_run is not None:raise CommandRejected('Support measurement cannot reuse a gravity fit')
        support=load(support_pose);free=True
    require_hardware_available('compensation_probe')
    session_plan=support.plan(execute=True) if support else plan(execute=True,free=free,deflection=deflection,light_drag=light_drag)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    events=directory/'events.jsonl'
    def emit(kind,**fields):
        with events.open('a') as stream:stream.write(json.dumps(dict(event=kind,time=time.time(),**fields))+'\n')
    robot=None;before=None;after={};error=None;effects={};wire={};sample_count=0
    try:
        before=preflight();(directory/'preflight.json').write_text(json.dumps(before,indent=2)+'\n')
        from .position_probe import parked_pose_check
        # This is deliberately a main-arm-only entry.  The follower must be
        # disabled and fault-free, but its passive parked angle cannot block or
        # trigger any follower motion merely to test the leader.
        preflight_pose({'leader':before['leader']},check_pose=lambda q:parked_pose_check(q,wrist_yaw_tolerance_deg=10.))
        preflight_pose({'follower':before['follower']},check_pose=lambda q:q)
        from .manual_control import check_start_temperature
        check_start_temperature(before)
        if calibration_run is not None:
            from .manual_control import reuse_local_calibration
            from .load_hold import load_plan
            from .access import PROJECT_ROOT
            if deflection:
                from .deflection_calibration import reuse
                previous_calibration=reuse(calibration_run,before,load_plan()['reference'],
                    runs_root=PROJECT_ROOT/'runs/rebot_gravity_manual',now=time.time(),
                    expected_contract=session_plan['calibration_contract'],
                    yield_nm=session_plan['yield_torque_proxy_nm'],guide_kd=session_plan['position_kd'])
            else:
                previous_calibration=reuse_local_calibration(calibration_run,before,load_plan()['reference'],
                    runs_root=PROJECT_ROOT/'runs/rebot_gravity_manual',now=time.time())
            emit('local_calibration_source',source=str(Path(calibration_run).resolve()))
        else:
            previous_calibration=None
        arm=registration('leader')
        cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],can_adapter='socketcan',
            calibration_dir=arm['calibration'].parent,cameras={})
        robot=make_follower(cfg,emit,registered_role='leader',operation='compensation_probe',
            compensation_stage='official-free' if free else 'official-basic',startup_reason='official_basic_startup',
            accept_current_zero_once=accept_current_zero_once)
        if support is not None:robot._support_measurement_only=True
        robot.connect()
        kwargs=dict(previous_calibration=previous_calibration,free=free)
        if deflection:kwargs['deflection']=True
        if light_drag:kwargs['light_drag']=True
        if support is not None:kwargs['support']=support
        rows,effects,wire=run(robot,emit,directory,**kwargs);sample_count=len(rows)
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        emit('official_basic_error',error=error)
    finally:
        if robot is not None:
            try:robot.disconnect()
            except BaseException as exc:error=error or f'Cleanup: {type(exc).__name__}: {exc}'
        try:after=preflight()
        except BaseException as exc:error=error or f'Postflight: {type(exc).__name__}: {exc}'
        (directory/'postflight.json').write_text(json.dumps(after,indent=2)+'\n')
    if sample_count==0 and events.exists():
        sample_count=sum(1 for line in events.read_text().splitlines() if '"event": "manual_sample"' in line)
    disabled=len(after)==2 and all(not report['blockers'] and all(v['mode']==0 and v['flags']==0 for v in report['samples'][-1].values()) for report in after.values())
    follower_untouched=bool(before and after and all(v['mode']==0 and v['flags']==0 for report in (before['follower'],after['follower']) for sample in (report['samples'][0],report['samples'][-1]) for v in sample.values()))
    report=dict(test=('Position-supported spring-deflection guidance candidate' if deflection else 'Locally calibrated velocity lock')+', registered leader only',
        plan=session_plan,passed=None if free else bool(error is None and disabled and effects.get('passed')),
        execution_passed=bool(error is None and disabled and effects and not effects.get('fault')),
        motion_acceptance='support measurement only; no hand-guidance acceptance' if support else 'requires operator observations and trajectory review' if free else 'fixed test criteria',
        error=error,samples=sample_count,effects=effects,wire=wire,final_all_disabled=disabled,
        follower_never_enabled_by_this_entry=follower_untouched,output_directory=str(directory),
        calibration_source_run=str(calibration_run) if calibration_run is not None else None,
        production_gate_changed=False,gravity_reference_file_changed=False,training_eligible=False)
    (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
