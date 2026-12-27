"""Owner-thread, acknowledged and fault-latched hand-guidance experiment."""
import logging
import time

import numpy as np

from .dual_control import vector
from .feedback import MotorFeedbackError
from .joints import JOINTS
from .lifecycle import CommandRejected,ThermalReturnRequired
from .manual_control import (CALIBRATION_SECONDS, CaptureHold, EncoderVelocity,
    OperatorMailbox, VelocityLock, HandGuideDamping, calibration_target, check_manual_excursion, identify_gravity, smooth, thermal_pretrip)
from .native_homing import HomingTimeout, homing_deadline
from .position_probe import KP, KD


def results(rows, trials, calibration, capture_verified, fault):
    holds = {}
    for name in ('entry_hold', 'release_one', 'release_two'):
        part = [r for r in rows if r['phase'] == name]
        enough = len(part)>30 and part[-1]['elapsed_s']-part[0]['elapsed_s']>=7.8
        drift = (np.max(np.abs(np.array([r['physical_deg'][:6] for r in part])
                              -np.array(part[0]['physical_deg'][:6])), axis=0)
                 if part else np.full(6, float('inf')))
        locked = bool(part) and all(r['lock_state']=='LOCKED' for r in part[10:])
        holds[name] = dict(passed=bool(enough and np.max(drift)<=5. and locked),
                           duration_s=part[-1]['elapsed_s']-part[0]['elapsed_s'] if part else 0.,
                           drift_deg=drift.tolist(), locked=locked)
    drags = {}
    for name in ('push_one', 'push_two'):
        part = [r for r in rows if r['phase']==name]
        excursion = np.ptp([r['physical_deg'][:6] for r in part], axis=0) if len(part)>1 else np.zeros(6)
        followed = any(r['lock_state']=='FOLLOW' for r in part)
        drags[name] = dict(passed=bool(trials.get(name) and followed and np.max(excursion[1:4])>=2.),
                           excursion_deg=excursion.tolist(), operator_release_confirmed=bool(trials.get(name)))
    loaded_axes = int(np.count_nonzero(np.maximum(drags['push_one']['excursion_deg'],
                                                  drags['push_two']['excursion_deg'])[1:4]>=2.))
    return dict(passed=bool(not fault and capture_verified and calibration and loaded_axes>=2 and
                           all(r['passed'] for r in holds.values()) and all(r['passed'] for r in drags.values())),
                holds=holds, drags=drags, capture_verified=capture_verified,
                calibration=calibration, fault=fault, loaded_axes_with_two_degree_motion=loaded_axes)


def run(robot, emit, directory, *, previous_calibration=None,free=False,support=None,deflection=False,light_drag=False):
    from .load_hold import load_plan
    from .native_manual import NativeManualSender
    from .official_basic import (GRAVITY_SCALE, MANUAL_EXCURSION_DEG,
                                 OFFICIAL_KP, OFFICIAL_KD, OfficialWireAudit, manual_ff_caps, plan)
    from .reference_dose import recipe as approach_recipe
    from .signals import ShutdownSignals
    from contextlib import closing
    scope = robot._compensation_probe
    if deflection and (not free or support is not None):
        raise CommandRejected('Deflection guidance requires a dedicated free manual session')
    if light_drag and not deflection:
        raise CommandRejected('Lighter guidance requires deflection mode')
    from .deflection_guide import (YIELD_NM,LIGHT_YIELD_NM,LIGHT_KD,
        LIGHT_DAMPING_BEGIN_DEG_S,LIGHT_DAMPING_FULL_DEG_S)
    yield_nm=LIGHT_YIELD_NM if light_drag else YIELD_NM
    if scope.stage != ('official-free' if free else 'official-basic'):
        raise CommandRejected('Wrong hand-guidance scope')
    reference = np.asarray(load_plan()['reference'])
    bounds = np.asarray([robot.config.joint_limits[j] for j in JOINTS])
    sender = NativeManualSender(robot)
    wire = OfficialWireAudit(robot.config.port,free=free)
    ff_caps=manual_ff_caps(free=free)
    mailbox = OperatorMailbox(directory)
    velocity = EncoderVelocity()
    rows, calibration_rows, trials = [], [], {}
    scale, calibration, fault = GRAVITY_SCALE.copy(), None, None
    if previous_calibration is not None:
        scale,calibration=previous_calibration
        scale=np.asarray(scale,dtype=float).copy()
        emit('local_calibration_reused',scale=scale.tolist(),evidence=calibration)
    phase, phase_start, start = 'approach', time.monotonic(), time.monotonic()
    q = np.zeros(7)
    target, ff, kp, kd = q.copy(), np.zeros(6), np.array(KP), np.array(KD)
    last_frame = (target.copy(), ff.copy(), kp.copy(), kd.copy())
    capture, lock, anchor, quiet_since = None, None, None, None
    capture_verified, last_status, ramp_origin = False, -1., None
    capture_excursion_latched = False
    thermal_return_pending=False
    manual_origin = None
    damping = None
    guide_kp=np.array(KP) if deflection else OFFICIAL_KP.copy()
    guide_kd=np.array(KD) if deflection else OFFICIAL_KD.copy()
    if light_drag:guide_kd=LIGHT_KD.copy()
    support_complete = clearance_confirmed = False
    if support is not None:
        if not free or previous_calibration is not None or not getattr(robot,'_support_measurement_only',False):
            raise CommandRejected('Support measurement requires its dedicated native-position entry')
        scale = np.ones(6)

    def transition(name, now):
        nonlocal phase, phase_start, last_status, quiet_since
        phase, phase_start, last_status, quiet_since = name, now, -1., None
        emit('manual_phase', phase=name, elapsed_s=now-start)
        print('MANUAL_PHASE '+name, flush=True)

    emit('manual_started', plan=support.plan(execute=True) if support else plan(execute=True,free=free,deflection=deflection,light_drag=light_drag), directory=str(directory))
    print('MANUAL_RUN '+str(directory), flush=True)
    try:
        with closing(ShutdownSignals()) as signals:
            while True:
                try:
                    now = time.monotonic()
                    support_axis = support_direction = None
                    age, elapsed = now-phase_start, now-start
                    if signals.shutdown_event.is_set() and phase not in ('fault_hold','return_hold'):
                        raise CommandRejected('Software stop requested; holding until explicit home acknowledgement')
                    with homing_deadline(.4):
                        q, health = robot.sft_home.feedback().refresh_disabled()
                        q = vector(q)
                        temperature=float(health['temperature_max'])
                        thermal_pretrip(temperature,phase)
                        raw, speed = velocity.update(now, q)
                        model = np.asarray(scope.gravity(q), dtype=float)
                        if model.shape!=(6,) or not np.isfinite(model).all():
                            raise CommandRejected('Invalid gravity model')
                        capture_phase=phase in ('fault_hold','return_hold','capture_check')
                        if not capture_phase and np.any(np.abs(model)>ff_caps-.25):
                            raise CommandRejected('Gravity model outside bounded envelope')
                        if np.any(q<bounds[:,0]-.1) or np.any(q>bounds[:,1]+.1):
                            raise MotorFeedbackError('Measured pose outside registered physical limits')
                        # Local experiment guard is stricter than the previous 45 deg/s.
                        if phase not in ('fault_hold', 'return_hold', 'capture_check'):
                            if np.max(np.abs(raw[:6]))>30. or np.max(np.abs(speed[:6]))>20.:
                                raise CommandRejected('Hand-guidance speed guard: '+str(speed.tolist()))
                            if support is not None and max(np.max(np.abs(raw[:6])),np.max(np.abs(speed[:6])))>8.:
                                raise CommandRejected('Native support measurement speed guard')
                        full_ff = model*scale
                        if not capture_phase and np.any(np.abs(full_ff)>ff_caps):
                            raise CommandRejected('Scaled feedforward outside bounded envelope')
                        kp, kd, ff = np.array(KP), np.array(KD), np.zeros(6)
                        allow = ['home']
                        lock_state = 'NATIVE'
                        if phase == 'approach':
                            target = np.asarray(approach_recipe(min(age,32.))[0])
                            if np.max(np.abs(target[:6]-q[:6]))>5.:
                                raise CommandRejected('Recorded approach tracking error exceeds 5 degrees')
                            if age>=36.:
                                if support is not None:
                                    transition('support_route',now)
                                elif previous_calibration is None:
                                    transition('bidirectional_calibration',now)
                                else:
                                    # Admission check only: do not refit a gravity
                                    # scale from this single static load sample.
                                    static_pd=np.asarray(KP)*np.deg2rad(target[:6]-q[:6])
                                    for axis in (1,2,3):
                                        margin=max(.7,2*calibration[str(axis+1)]['friction_nm']+.2)
                                        if abs(static_pd[axis]-full_ff[axis])>margin:
                                            raise CommandRejected('Current native load disagrees with reused local calibration')
                                    emit('current_load_consistent',pd_nm=static_pd.tolist(),model_ff_nm=full_ff.tolist())
                                    ramp_origin=(q.copy(),*[x.copy() for x in last_frame])
                                    transition('compliant_ramp',now)
                        elif phase.startswith('support_'):
                            if support is None:raise CommandRejected('Missing support program')
                            target=support.target.copy()
                            if phase=='support_route':
                                target=support.route(age)
                                if age>=support.route_seconds:transition('support_ready',now)
                            elif phase=='support_ready':
                                allow+=['clear']
                            elif phase=='support_sweep':
                                target,support_axis,support_direction=support.sweep(min(age,60.))
                                if age>=60.:
                                    support_complete=True
                                    transition('support_completed',now)
                            elif phase!='support_completed':
                                raise CommandRejected('Unknown native support phase')
                        elif phase == 'bidirectional_calibration':
                            target, axis, direction = calibration_target(min(age,CALIBRATION_SECONDS),reference)
                            if np.max(np.abs(target[:6]-q[:6]))>5.:
                                raise CommandRejected('Calibration tracking error exceeds 5 degrees')
                            torques = [float(robot.motors[j].get_state().torq) for j in JOINTS]
                            calibration_rows.append(dict(q=q.tolist(), target=target.tolist(), model=model.tolist(),
                                velocity=speed.tolist(), axis=axis, direction=direction, torques=torques))
                            emit('bidirectional_sample',elapsed_s=elapsed,**calibration_rows[-1])
                            if age>=CALIBRATION_SECONDS:
                                if deflection:
                                    scale,calibration=identify_gravity(calibration_rows,deflection_yield_nm=yield_nm)
                                else:
                                    scale, calibration = identify_gravity(calibration_rows)
                                emit('paired_gravity_identified', scale=scale.tolist(), evidence=calibration,
                                     validity='local experiment only; not a production calibration')
                                ramp_origin = (q.copy(), *[x.copy() for x in last_frame])
                                transition('compliant_ramp',now)
                        elif phase in ('compliant_ramp','compliant_ramp_after_capture'):
                            # Start from the previous static torque, then approach g(q)
                            # and a fixed measured anchor without an abrupt gain/FF step.
                            from .guidance import entry_frame
                            base = ramp_origin[0]
                            target,ff,kp,kd=entry_frame(age,ramp_origin,full_ff,
                                guide_kp=guide_kp,guide_kd=guide_kd)
                            if np.max(np.abs(q[:6]-base[:6]))>5.:
                                raise CommandRejected('Compliant transition drift exceeds 5 degrees')
                            if age>=8.:
                                if deflection:
                                    from .guidance import SupportedGuidance
                                    lock=SupportedGuidance(target,bounds,light=light_drag)
                                else:
                                    lock = VelocityLock(target)
                                damping = (HandGuideDamping(floor=guide_kd,
                                               begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,
                                               full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
                                           if light_drag else HandGuideDamping())
                                anchor = q.copy()
                                manual_origin = q.copy()
                                transition('pre_capture_hold' if not capture_verified else 'entry_hold',now)
                        elif phase in ('capture_check','fault_hold','return_hold'):
                            target, ff, kp, kd = capture.frame(now)
                            if np.max(np.abs(q[:6]-capture.q[:6]))>5.:
                                # Tracking error is not evidence of failed CAN,
                                # overheating or a motor fault. Keep the same
                                # capture/target: repeatedly recapturing q would
                                # let external motion drag the safety hold along.
                                if not capture_excursion_latched:
                                    emit('capture_excursion_latched', phase=phase,
                                         drift_deg=(q-capture.q).tolist(),
                                         disposition='retain monitored hold; require fresh home acknowledgement')
                                capture_excursion_latched = True
                                thermal_return_pending=False
                                fault = fault or 'CommandRejected: Captured hold moved more than 5 degrees'
                                if phase != 'fault_hold':
                                    if phase == 'capture_check':
                                        capture_verified = False
                                    # This also revokes an in-progress home
                                    # acknowledgement if its capture fails.
                                    transition('fault_hold',now)
                            quiet_since = (now if quiet_since is None else quiet_since) if np.max(np.abs(speed[:6]))<.6 else None
                            if phase=='capture_check' and age>=5. and quiet_since is not None and now-quiet_since>=1.:
                                capture_verified = True
                                emit('capture_check_passed', drift_deg=(q-capture.q).tolist())
                                ramp_origin = (q.copy(), target.copy(), ff.copy(), kp.copy(), kd.copy())
                                transition('compliant_ramp_after_capture',now)
                            elif phase=='capture_check' and age>8.:
                                raise CommandRejected('Capture did not settle')
                            if phase=='return_hold' and age>=3. and quiet_since is not None and now-quiet_since>=1.:
                                emit('automatic_thermal_home_ready' if thermal_return_pending else 'operator_authorized_home_ready', settled_seconds=now-quiet_since)
                                break
                            if phase=='fault_hold':
                                lock_state = 'FAULT_LATCHED'
                        else:
                            if not free:
                                check_manual_excursion(q,manual_origin,MANUAL_EXCURSION_DEG)
                            active = phase in ('push_one','push_two','free_guidance')
                            if deflection:
                                target,ff,kp,kd=lock.frame(now,q,speed,full_ff,allow_follow=active)
                            else:
                                target = lock.update(now,q,speed,allow_follow=active)
                                ff,kp,kd=full_ff,guide_kp.copy(),guide_kd.copy()
                                if free:kd=damping.update(now,speed)
                            lock_state = lock.state
                            if phase in ('pre_capture_hold','entry_hold','release_one','release_two'):
                                if np.max(np.abs(q[:6]-anchor[:6]))>5.:
                                    raise CommandRejected('Hands-off drift exceeds 5 degrees')
                                if age>=8.:
                                    if deflection:
                                        if np.any(np.abs(lock.force_proxy_nm)>.75*yield_nm):
                                            raise CommandRejected('Initial support bias consumes yielding margin')
                                    if phase=='pre_capture_hold':
                                        capture = CaptureHold(now,q,target,ff,kp,kd)
                                        capture_excursion_latched = False
                                        transition('capture_check',now)
                                    else:
                                        transition({'entry_hold':'ready_free' if free else 'ready_one','release_one':'ready_two','release_two':'completed_hold'}[phase],now)
                            if phase in ('ready_one','ready_two','ready_free'):
                                allow += ['push']
                            if active:
                                allow += ['released']
                                if not free and age>90.:
                                    raise CommandRejected('Operator hand-push window expired; holding, not homing')
                            if phase.startswith('settling_'):
                                if lock.state=='LOCKED' and np.max(np.abs(speed[:6]))<.6:
                                    anchor = q.copy()
                                    transition('release_'+phase.split('_')[1],now)
                                elif age>2.:
                                    raise CommandRejected('Motion did not stop within 2 seconds after release acknowledgement')
                            if not free and phase in ('ready_one','ready_two','completed_hold') and age>300.:
                                raise CommandRejected('Operator acknowledgement timeout; holding, not homing')

                        if support is not None and not capture_phase:
                            if np.max(np.abs(target[:6]-q[:6]))>5.:
                                raise CommandRejected('Native support tracking error exceeds 5 degrees')
                            if np.any(ff!=0) or not np.array_equal(kp,KP) or not np.array_equal(kd,KD):
                                raise CommandRejected('Support measurement changed native position gains/feedforward')
                        if deflection and (not np.allclose(kp,KP,rtol=0,atol=1e-9)
                                           or np.any(kd<guide_kd-1e-9) or np.any(kd>np.asarray(KD)+1e-9)):
                            raise CommandRejected('Deflection guidance must retain native stiffness and bounded damping')
                        # Publish phase-bound commands before accepting an acknowledgement.
                        if elapsed-last_status>=.25 or mailbox.phase!=phase:
                            mailbox.status(phase, allowed_actions=allow, elapsed_s=elapsed, phase_elapsed_s=now-phase_start,
                                physical_deg=q.tolist(), velocity_deg_s=speed.tolist(), lock_state=lock_state,
                                fault=fault, gravity_scale=scale.tolist(), capture_verified=capture_verified,
                                capture_excursion_latched=capture_excursion_latched,
                                temperature_max_c=temperature,thermal_warning=temperature>=60.,
                                automatic_thermal_home=thermal_return_pending,
                                mode='support-measurement' if support else 'free' if free else 'fixed_acceptance',
                                guidance_controller='deflection' if deflection else 'native-support' if support else 'velocity',
                                deflection_profile='lighter' if light_drag else 'standard' if deflection else None,
                                support_pose=support.pose if support else None,
                                contact_clearance_confirmed=clearance_confirmed,
                                manual_origin_deg=manual_origin.tolist() if manual_origin is not None else None,
                                calibration=calibration)
                            last_status = elapsed
                        command = mailbox.poll(allow)
                        if command:
                            emit('operator_acknowledgement', action=command, phase=phase)
                        if command=='home':
                            capture = CaptureHold(now,q,*last_frame)
                            capture_excursion_latched = False
                            transition('return_hold',now)
                            target,ff,kp,kd = capture.frame(now)
                        elif command=='clear' and phase=='support_ready':
                            if np.max(np.abs(speed[:6]))>=.6:
                                raise CommandRejected('Support pose must settle before clearance acknowledgement')
                            clearance_confirmed=True
                            transition('support_sweep',now)
                        elif command=='push' and phase in ('ready_one','ready_two'):
                            transition('push_'+phase.split('_')[1],now)
                        elif command=='push' and phase=='ready_free':
                            transition('free_guidance',now)
                        elif command=='released' and phase=='free_guidance':
                            emit('free_operator_release_mark',elapsed_s=elapsed,physical_deg=q.tolist(),lock_state=lock.state)
                        elif command=='released' and phase in ('push_one','push_two'):
                            trials[phase] = True
                            transition('settling_'+phase.split('_')[1],now)
                        scope.authorize_official_frame(target,ff,kp,kd)
                        sender.prepare(target,kp=kp,kd=kd,gravity=ff,
                            gripper_kp=robot.config.gripper_mit_kp,gripper_kd=robot.config.gripper_mit_kd,
                            gripper_feedforward_limit=robot.config.gripper_mit_torque_limit)
                        sender.send()
                        last_frame = (target.copy(),ff.copy(),kp.copy(),kd.copy())
                        wire.check()
                        if elapsed>=2 and wire.seen!=set(range(1,8)):
                            raise CommandRejected('Missing native wire observations')
                    row = dict(elapsed_s=elapsed, phase=phase, physical_deg=q.tolist(),
                        target_physical_deg=target.tolist(), native_gravity_prediction_nm=model.tolist(),
                        feedforward_nm=ff.tolist(), position_kp=kp.tolist(), position_kd=kd.tolist(),
                        gravity_scale=scale.tolist(), encoder_velocity_deg_s=speed.tolist(),
                        raw_velocity_deg_s=raw.tolist(),lock_state=lock_state,health=health)
                    if deflection:
                        row.update(guidance_controller='deflection',
                            deflection_profile='lighter' if light_drag else 'standard',
                            force_proxy_nm=lock.force_proxy_nm.tolist() if lock is not None else None)
                    if support is not None:
                        row.update(support_axis=support_axis,support_direction=support_direction,
                            reported_torque_nm=[float(robot.motors[j].get_state().torq) for j in JOINTS])
                    rows.append(row)
                    emit('manual_sample',**row)
                    time.sleep(.02)
                except (MotorFeedbackError,HomingTimeout) as exc:
                    # A motor/temperature/communication fault uses the shared emergency path.
                    logging.getLogger(__name__).warning('Manual feedback fault (non-blocking): %s', exc)
                    raise
                except BaseException as exc:
                    if phase=='fault_hold':
                        # A broken hold implementation cannot block shutdown homing.
                        logging.getLogger(__name__).warning('Manual hold failure (non-blocking): %s', exc)
                        raise
                    fault = fault or f'{type(exc).__name__}: {exc}'
                    thermal_return_pending=isinstance(exc,ThermalReturnRequired)
                    if thermal_return_pending:
                        emit('automatic_thermal_return_requested',reason=str(exc))
                        print('[温度自动回零] 已停止手推控制，捕获保持后自动回零，请停止触碰。',flush=True)
                    emit('manual_fault_latched', reason=fault, physical_deg=q.tolist(),
                         last_target_deg=last_frame[0].tolist())
                    with homing_deadline(.4):
                        q, _ = robot.sft_home.feedback().refresh_disabled()
                        q = vector(q)
                    now = time.monotonic()
                    capture = CaptureHold(now,q,*last_frame)
                    capture_excursion_latched = False
                    sender.reset()
                    scope.pending = None
                    velocity = EncoderVelocity()
                    transition('return_hold' if thermal_return_pending else 'fault_hold',now)
    finally:
        sender.reset()
        scope.pending = None
        wire.close()
    if support is not None:
        from .support_probe import review
        result=review(rows,complete=support_complete,clearance_confirmed=clearance_confirmed,fault=fault)
    elif free:
        manual=[r for r in rows if r['phase']=='free_guidance']
        motion=np.ptp([r['physical_deg'][:6] for r in manual],axis=0).tolist() if len(manual)>1 else [0.]*6
        result=dict(passed=None,mode='free',fault=fault,capture_verified=capture_verified,
            calibration=calibration,free_samples=len(manual),measured_excursion_deg=motion,
            follow_frames=sum(r['lock_state']=='FOLLOW' for r in manual),
            locked_frames=sum(r['lock_state']=='LOCKED' for r in manual),
            full_workspace_gravity_validated=False,motion_acceptance='operator observations and trajectory review required')
    else:
        result = results(rows,trials,calibration,capture_verified,fault)
    emit('manual_complete',effects=result)
    return rows,result,dict(seen=sorted(wire.seen),peak_feedforward_nm=wire.peak_ff,last=wire.last)
