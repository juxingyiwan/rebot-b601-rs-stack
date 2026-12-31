"""Operator-started ordinary-v0 grasp/place episode, with explicit outcome labels."""
import argparse
from runtime_config import validate_execution_horizon, SMOOTHING_DEFAULTS, add_smoothing_arguments, validate_smoothing_options, load_profile, parse_bool, validate_display_options, validate_startup_options
from collections import deque
from contextlib import ExitStack, nullcontext
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import select
import signal
import sys
import termios
import threading
import time
import tty

import numpy as np
from capture import CameraRecorder, CameraRecovering
from camera_streams import CAMERA_MAX_AGE_SECONDS
from client import ReadOnlyHardware, MODEL_SHA, TASK, ADAPTER_VERSION, query, configure_transport, close_transport
import uuid
from episode_guard import EpisodeGuard, accept_chunk, accept_unfiltered_chunk
from async_actions import stitch_async_chunk, stitch_continuous_chunk
from feedback import FeedbackMonitor, enable_motor_with_diagnostics, motor_fault_reason
from wire import JOINTS
from shutdown import EpisodeInterrupted, disconnect_with_reset, shutdown_console, prepare_shutdown_feedback
from live_display import RerunDisplay
from startup_home import home_before_policy
from chunk_smoothing import ChunkSmoother
from async_log import AsyncLog


def main():
    from session_lock import protect_session_lock
    protect_session_lock()
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    parser.add_argument('--duration',type=float,default=50)
    parser.add_argument('--output',required=True)
    parser.add_argument('--recording-camera-json',default='{}',help='Independent recording-only camera settings')
    parser.add_argument('--endpoint',default=load_profile()['endpoint'])
    parser.add_argument('--execution-mode',choices=('serial',),default='serial')
    # Historical alignment helpers are internal; the operational CLI is serial-only.
    parser.set_defaults(prefetch_after_actions=0,async_alignment='continuous',alignment_corridor_deg=3.)
    parser.add_argument('--compress-requests',action='store_true')
    parser.add_argument('--save-wam-video',type=parse_bool,default=False)
    parser.add_argument('--wam-denoising-steps',type=int,choices=(1,2,3,5),default=1)
    parser.add_argument('--wam-video-fps',type=int,choices=range(1,31),default=2)
    parser.add_argument('--denoising-steps',type=int,choices=(1,2,3,5),default=5)
    parser.add_argument('--disable-action-filters',action='store_true',
                        help='Disable response age/trajectory checks; execution horizon still selects a prefix')
    parser.add_argument('--display-data','--display_data',type=parse_bool,nargs='?',const=True,default=False)
    parser.add_argument('--display-ip','--display_ip')
    parser.add_argument('--display-port','--display_port',type=int)
    parser.add_argument('--startup-home','--startup_home',type=parse_bool,nargs='?',const=True,default=True)
    parser.add_argument('--startup-gripper-speed-deg-s','--startup_gripper_speed_deg_s',type=float,default=60.)
    add_smoothing_arguments(parser)
    parser.add_argument('--execution-horizon','--execution_horizon',type=int,default=8)
    from robot_init import add_arguments as add_robot_init_arguments,validate_options as validate_robot_init,sample_plan,move_after_home,bounded_init,check_tick_budget,confirm_ready_pose
    add_robot_init_arguments(parser)
    args=parser.parse_args()
    from recording_camera import RecordingCamera, validate_options as validate_recording_camera
    from client import TOP, WRIST
    recording_options=validate_recording_camera(json.loads(args.recording_camera_json), (TOP, WRIST))
    overview=None
    try:
        vars(args).update(validate_robot_init(vars(args)))
        validate_display_options(vars(args))
        validate_startup_options(vars(args))
        validate_smoothing_options(vars(args))
        validate_execution_horizon(vars(args))
    except ValueError as exc:parser.error(str(exc))
    if not math.isfinite(args.duration) or args.duration<1:
        raise SystemExit('duration must be finite and at least 1 second')
    if args.execute and not sys.stdin.isatty():raise SystemExit('Run --execute in the on-site operator terminal')
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    from session_lock import resolve_can_lock_path
    can_lock_path=resolve_can_lock_path()
    can_lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock_stack=ExitStack()
    try:
        lock=lock_stack.enter_context((root/'control.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock,lock,fcntl.LOCK_UN)
        can_lock=lock_stack.enter_context(can_lock_path.open('a'))
        fcntl.flock(can_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock,can_lock,fcntl.LOCK_UN)
    except BaseException:
        lock_stack.close()
        raise
    (out/'process.pid').write_text(str(os.getpid()))
    from demo_protocol import PROTOCOL, snapshot_environment, finalize_demo
    metadata=dict(demo_protocol=PROTOCOL,checkpoint_step=load_profile()['checkpoint_step'],robot_init=validate_robot_init(vars(args)),save_wam_video=args.save_wam_video,wam_denoising_steps=args.wam_denoising_steps,wam_video_fps=args.wam_video_fps,model_sha256=MODEL_SHA,adapter_version=ADAPTER_VERSION,task=TASK,duration_limit_s=args.duration,
                  control_hz=30,chunk_size=16,execution_horizon=args.execution_horizon,target_execution=('continuous_chunk_quintic' if args.smooth_actions else 'lerobot_native'),
                  client_target_speed_limit_enabled=args.smooth_actions,client_tracking_target_clip_enabled=False,
                  smoothing={name:getattr(args,name) for name in SMOOTHING_DEFAULTS},
                  smoothing_scope='policy_targets_only; native_startup_pause_shutdown_unchanged',
                  waypoint_semantics=('curve_knots_sampled_at_30hz; endpoint_command_exact; not_motor_arrival_ack' if args.smooth_actions else 'original_targets_sent_not_motor_arrival_ack'),
                  driver_joint_limits_enabled=True,clipping_source='driver_joint_limits',
                  execution_mode=args.execution_mode,
                  logging_backend='bounded_async_jsonl_and_predictions',logging_queue_capacity=2048,
                  smoothing_time_policy=('extend_to_preserve_waypoints_and_derivative_limits' if args.smooth_actions else 'native_30hz_no_client_retiming'),
                  camera_backend='independent_readers_timestamp_pairing',camera_max_skew_s=.05,
                  camera_max_age_s=CAMERA_MAX_AGE_SECONDS,camera_recovery_s=3.,camera_max_reopens=6,video_queue_capacity=60,
                  camera_fault_policy='stop_and_home_without_resume',
                  nonmotor_fault_exit='home_then_disconnect_when_motor_feedback_healthy',
                  fixed_post_chunk_settle_s=0.,shutdown_stale_recovery_timeout_s=1.,
                  shutdown_stale_recovery_settle_s=.25,
                  prefetch_after_actions=args.prefetch_after_actions,
                  action_filters_disabled=args.disable_action_filters,
                  response_age_check_enabled=not args.disable_action_filters,
                  response_trajectory_check_enabled=not args.disable_action_filters,
                  action_prefix_trimming_enabled=(not args.disable_action_filters and args.execution_mode=='async'),
                  timing=(f'hold_and_observe_then_execute_{args.execution_horizon}' if args.execution_mode=='serial' else
                          'one_inflight_one_ready; full_chunks_without_age_or_path_checks' if args.disable_action_filters else
                          'one_inflight_one_ready; prefetch_during_execution; measured_path_suffix_at_boundary'),
                  async_alignment=args.async_alignment,alignment_corridor_deg=args.alignment_corridor_deg,
                  request_compression=args.compress_requests,
                  denoising_steps=args.denoising_steps,
                  action_units='recorded_commands_before_driver_sign_and_gripper_scale',
                  feedback_units='physical_motor_degrees',
                  shutdown='driver_disconnect_auto_reset',
                  startup_home=args.startup_home,startup_gripper_speed_deg_s=args.startup_gripper_speed_deg_s,
                  communication_retry='disabled_fail_episode_on_transport_error',
                  request_timeout_s=15.,max_response_age_s=30.,max_state_drift_arm_deg=180.,max_state_drift_gripper_deg=300.,
                  duration_excludes_communication_retries=False,
                  video_start='policy_ready_after_startup_home_and_optional_robot_init',
                  video_stop='duration_deadline_or_early_exit_before_shutdown_home',
                  gripper='model_control',video_nominal_fps=30,video_timing='use camera_timestamps.jsonl for actual time',
                  display_data=args.display_data,display_ip=args.display_ip,display_port=args.display_port,
                  display_action_units='physical_motor_degrees',
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.py')})
    (out/'config.json').write_text(json.dumps(metadata,indent=2))
    report=dict(outcome='not_started',preflight_passed=False,policy_commands=0,queries=0,rejected_queries=0,
                errors=[],operator_label=None,started_at=time.time())
    h=monitor=camera=pool=display=None;enabled=[];terminal=None;shutting_down=False
    all_motors_enabled=False;pending=None;previous_signals={};started=None;clipped=None
    recording_deadline=None
    last_observed=None;hold_target=None;guard=None
    log=AsyncLog(out)
    event_lock=threading.Lock();retry_lock=threading.Lock();cancel_query=threading.Event()
    retry_clock=dict(start=None,total=0.,attempts=0)
    def event(kind,**data):
        row=dict(time=time.time(),monotonic=time.monotonic(),kind=kind,**data)
        try:log.append('events',row)
        except OSError as exc:
            if not shutting_down:raise
            if str(exc) not in report['errors']:report['errors'].append(str(exc))
            report['outcome']='fault'
    def transport_event(kind,**data):
        with retry_lock:
            if kind=='communication_retry':
                retry_clock['attempts']+=1
                if retry_clock['start'] is None:retry_clock['start']=data['request_started_monotonic']
            elif kind=='communication_recovered' and retry_clock['start'] is not None:
                retry_clock['total']+=time.monotonic()-retry_clock['start'];retry_clock['start']=None
        event(kind,**data)
    def retry_seconds(now):
        with retry_lock:
            return retry_clock['total']+(max(0.,now-retry_clock['start']) if retry_clock['start'] is not None else 0.)
    def stop_signal(signum,frame):
        if not shutting_down:
            cancel_query.set()
            raise EpisodeInterrupted(signum)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        previous_signals[sig]=signal.signal(sig,stop_signal)
    def key():
        try:
            if args.execute and select.select([sys.stdin],[],[],0)[0]:return sys.stdin.read(1)
        except (OSError,ValueError):pass
        return ''
    def holding_commands():
        # Freeze targets at the last measured arm pose; retain gripper grasp target.
        return dict(zip((j+'.pos' for j in JOINTS),(hold_target/guard.directions).tolist()))
    try:
        if args.display_data:
            display=RerunDisplay(out.name,ip=args.display_ip,port=args.display_port,
                                 include_overview=recording_options['enabled'])
            print('Rerun 已启用：双相机、关节实际角度与驱动目标角度（deg）。',flush=True)
        h=ReadOnlyHardware();robot=h.robot;monitor=FeedbackMonitor(robot)
        snapshot_environment(out,robot,dict(front=TOP,side=WRIST,overview=recording_options['device']))
        monitor.event=event
        init_plan=sample_plan(h.config,vars(args)) if args.robot_init else None
        report['robot_init']=dict(enabled=args.robot_init,requested=False)
        if init_plan:
            report['robot_init'].update(init_plan)
            event('robot_init_plan',**init_plan)
        metadata['driver_execution_config']={name:getattr(h.config,name) for name in (
            'joint_directions','joint_limits','max_relative_target','gravity_compensation',
            'mit_kp','mit_kd','gripper_mit_kp','gripper_mit_kd',
            'gripper_mit_torque_limit','gripper_mit_hold_torque_limit')}
        (out/'config.json').write_text(json.dumps(metadata,indent=2))
        initial,_=monitor.refresh_disabled();last_observed=initial.copy()
        report['initial_physical']=initial.tolist()
        report['before_startup_home_physical']=initial.tolist()
        report['startup_home']=dict(requested=False,reason='preflight_only' if args.preflight else ('awaiting_preflight' if args.startup_home else 'disabled'))
        print('Initial physical motor angles (deg): '+', '.join(
            f'{name}={value:.3f}' for name,value in zip(JOINTS,initial)),flush=True)
        for m in robot.motors.values():
            if hasattr(m, 'ensure_mode'):
                from motorbridge import Mode
                m.ensure_mode(Mode.MIT)
        guard=EpisodeGuard(h.config,initial);hold_target=guard.previous.copy()
        camera=CameraRecorder(h,out,record_immediately=False)
        if recording_options['enabled'] and (args.execute or args.display_data):
            overview=RecordingCamera(recording_options,out,save_video=args.execute,
                                     display=display.overview_sink() if display else None)
        def preflight_snapshot():
            # Only disabled startup may wait for acquisition recovery. Enabled
            # episodes use control_camera_snapshot and immediately return home.
            assert not all_motors_enabled
            deadline=time.monotonic()+3.;waiting=False
            while True:
                try:
                    images,frame=camera.snapshot()
                    if waiting:event('preflight_camera_ready',camera_generation=frame.get('camera_generation',0))
                    return images,frame
                except CameraRecovering as exc:
                    if not waiting:
                        event('preflight_camera_wait',reason=str(exc));waiting=True
                    if time.monotonic()>=deadline:
                        raise RuntimeError('Preflight camera recovery timed out: '+str(exc)) from exc
                    time.sleep(.02)
        preflight_snapshot()
        if overview and args.execute: overview.wait_ready()
        def init_transport():configure_transport(persistent=True,compress=args.compress_requests,steps=args.denoising_steps,
                                                cancel_event=cancel_query,on_retry=transport_event,
                                                return_wam=args.save_wam_video,wam_steps=args.wam_denoising_steps)
        init_transport()
        pool=ThreadPoolExecutor(max_workers=1,initializer=init_transport)
        def infer(index,generation,disabled=False,packet=None):
            if packet is None:
                images,frame=preflight_snapshot() if disabled else camera.snapshot()
                state,status=monitor.refresh_disabled() if disabled else monitor.snapshot()
                capture_sequence=-1;prefetched=False
            else:
                # The control thread owns live SDK access. The inference worker
                # receives immutable copies and only performs HTTP/file I/O.
                images,frame,state,status,capture_sequence,prefetched=packet
            obs=dict(primary_image=images[0],wrist_image=images[1],proprio=state)
            if disabled and display:display.publish(images,state)
            actions,response=query(args.endpoint,obs,frame['captured_at'])
            if args.save_wam_video:
                from wam_video import save_pair
                from client import transport_observation
                try:
                    saved=save_pair(out,index,transport_observation(obs),response,generation=generation,
                        execution_horizon=args.execution_horizon,steps=args.wam_denoising_steps)
                    response['wam']=saved
                except OSError as exc:
                    response['wam']={k:v for k,v in response['wam'].items() if k not in ('primary_image','wrist_image')}
                    response['wam_save_error']=str(exc);event('wam_save_failed',error=str(exc),query_index=index)
            result={**response,**frame,'state':state.tolist(),'generation':generation,'actions':actions.tolist(),
                    'index':index,'status':status,'capture_sequence':capture_sequence,'prefetched':prefetched}
            # Save only what the policy actually received; raw video is recorded separately.
            from client import transport_observation
            log.prediction(index,result,transport_observation(obs),actions)
            return result
        first=None
        for attempt in range(3):
            first=infer(attempt,-1,disabled=True)
            current,_=monitor.refresh_disabled()
            try:
                _,latest_frame=preflight_snapshot()
                if latest_frame.get('camera_generation',0)!=first.get('camera_generation',0):
                    raise ValueError('Camera restarted during preflight inference; use a new observation')
                if args.disable_action_filters:accept_unfiltered_chunk(first,-1)
                else:accept_chunk(first,time.monotonic(),current,-1)
                break
            except ValueError as exc:
                event('preflight_response_rejected',reason=str(exc))
                if attempt==2:raise
        report['preflight_passed']=True
        event('preflight_passed',inference_seconds=first['inference_seconds'],client_seconds=first['client_seconds'])
        print(f"预检通过：往返 {first['client_seconds']:.3f}s。日志：{out}",flush=True)
        if args.preflight:
            report['outcome']='preflight_only'
            return
        terminal=termios.tcgetattr(sys.stdin);tty.setcbreak(sys.stdin.fileno())
        if args.startup_home:
            print('启动回位：按当前电机零位回位并闭合夹爪，不重新校准。Ctrl+C 可中断。',flush=True)
        robot.send_action(holding_commands())
        for name in JOINTS:
            enabled.append(name);enable_motor_with_diagnostics(robot,name);robot.send_action(holding_commands())
        all_motors_enabled=True
        active_camera_generation=first.get('camera_generation',0)
        camera_fault=None
        def control_camera_snapshot():
            nonlocal camera_fault
            if camera_fault:raise RuntimeError(camera_fault)
            try:
                if overview: overview.check()
                images,frame=camera.snapshot()
                if frame.get('camera_generation',0)!=active_camera_generation:
                    raise RuntimeError('Camera acquisition was interrupted; return home instead of resuming')
                return images,frame
            except RuntimeError as exc:
                camera_fault='Camera fault: '+str(exc)
                cancel_query.set()
                try:diagnostics=camera.fault_diagnostics()
                except Exception as diagnostic_error:
                    diagnostics=dict(available=False,reason=str(diagnostic_error))
                if not isinstance(diagnostics,dict):
                    diagnostics=dict(available=False,reason='camera diagnostics unavailable')
                report['camera_fault_diagnostics']=diagnostics
                event('camera_fault_return_home',reason=camera_fault,policy_resume=False,
                      diagnostics=diagnostics)
                raise RuntimeError(camera_fault) from exc
        if args.startup_home:
            def publish_home(state,sent):
                nonlocal last_observed,hold_target
                last_observed=np.asarray(state).copy()
                hold_target=np.asarray([sent[j+'.pos'] for j in JOINTS],dtype=float)
                images,_=control_camera_snapshot()
                if display:display.publish(images,state,sent)
            initial=home_before_policy(robot,monitor,event,report['startup_home'],
                                      gripper_speed_deg_s=args.startup_gripper_speed_deg_s,publish=publish_home)
            last_observed=initial.copy();guard=EpisodeGuard(h.config,initial);hold_target=guard.previous.copy()
            # NativeHome completes its safe return despite a failed camera
            # preview. Never proceed into perturbation or policy afterwards.
            if camera_fault:raise RuntimeError(camera_fault)
            def check_init_interrupt():
                requested=key()
                if requested in ('q','s','f') or (out/'STOP').exists():
                    event('robot_init_operator_stop',key=requested)
                    raise EpisodeInterrupted(signal.SIGINT)
            if init_plan:
                initial=move_after_home(robot,monitor,event,report['robot_init'],init_plan,
                                       publish=publish_home,check_interrupt=check_init_interrupt)
            # Never use the pre-homing hold pose or preflight response for policy control.
            last_observed=initial.copy();guard=EpisodeGuard(h.config,initial);hold_target=guard.previous.copy()
            report['initial_physical']=initial.tolist()
            completed=(report['robot_init'] if init_plan else report['startup_home'])['completed_monotonic']
            if init_plan:
                hold_target=np.asarray(init_plan['target_physical_deg'],dtype=float)
                report['robot_init']['status']='awaiting_fresh_images'
            try:
                with bounded_init(2.) if init_plan else nullcontext():
                    fresh_deadline=time.monotonic()+2
                    while True:
                        if init_plan:check_init_interrupt()
                        tick=time.monotonic()
                        if tick>=fresh_deadline:raise RuntimeError('No fresh camera pair after startup homing')
                        images,frame=control_camera_snapshot()
                        fresh=frame['captured_monotonic']-frame.get('receive_duration',0)>=completed
                        if fresh:
                            if init_plan:
                                state,_=monitor.refresh_disabled()
                                check_tick_budget(tick,'policy-ready feedback')
                                initial=confirm_ready_pose(init_plan,state,report['robot_init'],event,frame)
                                last_observed=initial.copy();guard=EpisodeGuard(h.config,initial)
                                report['initial_physical']=initial.tolist()
                            break
                        monitor.snapshot()
                        robot.send_action(holding_commands())
                        if init_plan:check_tick_budget(tick,'camera-wait hold')
                        time.sleep(1/30)
            except BaseException as exc:
                if init_plan:
                    report['robot_init'].update(ok=False,policy_ready=False,
                        status='aborted' if isinstance(exc,KeyboardInterrupt) else 'failed')
                    report['robot_init']['errors'].append(type(exc).__name__+': '+str(exc))
                raise
            print(('扰动初始化后实际电机角度（deg）：' if init_plan else '回位后实际电机角度（deg）：')+', '.join(
                f'{name}={value:.3f}' for name,value in zip(JOINTS,initial)),flush=True)
        print('开始普通 v0 实验。p 暂停/继续；s 成功并结束；f 失败并结束；Ctrl+C 停止推理，自动回零后退出。',flush=True)
        with retry_lock:retry_clock.update(start=None,total=0.,attempts=0)
        report['outcome']='running';started=time.monotonic();generation=0;query_index=3
        recording_deadline=started+args.duration
        report['recording']=dict(started=True,start_monotonic=started,
            deadline_monotonic=recording_deadline,after_robot_init=bool(init_plan))
        event('recording_requested',**report['recording'])
        camera.start_recording(started=started,deadline=recording_deadline)
        if overview:overview.start(started=started,deadline=recording_deadline)
        event('recording_started',**report['recording'])
        pending=None;pending_generation=None;ready=None;chunk=None;frame_index=0;smoother=None;chunk_just_started=False
        report['source_actions_completed']=0
        report['planned_tail_actions']=0
        observation_after=None;predicted_action_count=16
        print(f'滚动执行：每次预测 16 个动作，执行前 {args.execution_horizon} 个，再重新观测和预测。',flush=True)
        if args.smooth_actions:
            print(f'动作平滑已启用：关节 {args.arm_speed_deg_s:g} deg/s、{args.arm_accel_deg_s2:g} deg/s²；'
                  f'夹爪电机 {args.gripper_speed_deg_s:g} deg/s、{args.gripper_accel_deg_s2:g} deg/s²。'
                  '保留原生限位后的路径点和末点，必要时延长时间；首尾平稳启停。',flush=True)
        active_query=None;source_offset=0;paused=False;settle_until=started
        control_camera_snapshot()
        history=deque(maxlen=256);control_sequence=0
        report.update(prefetched_queries=0,aligned_chunks=0,skipped_prefix_actions=0,
                      discarded_responses=0,execution_mode=args.execution_mode)
        previous=started-1/30;deadline=started;rejected_consecutive=0;clipped=np.zeros(7,dtype=int)
        previous_tick_timing={}
        def pause(reason,outcome=None):
            nonlocal paused,generation,chunk,hold_target,ready
            paused=True;generation+=1;chunk=None;ready=None
            hold_target=guard.previous.copy()
            hold_target=np.clip(hold_target,*guard.limits.T)
            if outcome:report['outcome']=outcome
            event('hold',reason=reason,outcome=report['outcome'])
            print(f'已暂停并保持姿态：{reason}。p 继续；Ctrl+C 自动回零并退出。',flush=True)
        def finish(reason,outcome):
            nonlocal generation,chunk,ready
            generation+=1;chunk=None;ready=None
            report['outcome']=outcome
            report['stop_reason']=reason
            event('stop_requested',reason=reason,outcome=outcome)
        while True:
            time.sleep(max(0,deadline-time.monotonic()))
            now=time.monotonic();dt=now-previous;previous=now;deadline=now+1/30
            tick_timing=dict(loop_started_monotonic=now,control_dt_s=dt)
            k=key()
            if (out/'STOP').exists():
                finish('operator_stop_file','aborted')
                break
            if k in ('s','f'):
                report['operator_label']='success' if k=='s' else 'failure'
                finish(report['operator_label'],report['operator_label'])
                break
            if k=='p':
                if not paused:pause('operator_pause')
                elif report['outcome']=='running' and not (out/'STOP').exists():
                    paused=False;generation+=1;settle_until=now;event('resume')
            # Duration is wall-clock experiment time, including pauses/inference.
            # Begin safe shutdown at the deadline, even with an unfinished chunk.
            if now>=recording_deadline:
                finish('time_limit','timeout')
                break
            try:
                tick_timing['input_done_monotonic']=time.monotonic()
                tick_stage='deadline_check'
                if not (math.isfinite(dt) and dt > 0):raise RuntimeError('Invalid control interval')
                if dt>.15:
                    logging.getLogger(__name__).warning('Control loop tick delayed: %.3fs', dt)
                    event('control_tick_delayed', stage=tick_stage, control_dt_s=dt)
                tick_stage='log_health';log.check()
                tick_stage='feedback'
                observed,status=monitor.snapshot();last_observed=observed.copy()
                tick_timing['feedback_done_monotonic']=time.monotonic()
                tick_stage='camera'
                images,frame=control_camera_snapshot()
                observed_at=time.monotonic()
                tick_timing['camera_done_monotonic']=observed_at
                tick_stage='planning'
                control_sequence+=1;history.append((control_sequence,observed.copy()))
                if pending is not None and pending.done():
                    completed=pending;pending=None;report['queries']+=1
                    if paused or pending_generation!=generation:
                        # Consume the exception as well: an obsolete request must
                        # not overwrite a manual success label or resume a run.
                        try:completed.result()
                        except Exception:pass
                        report['discarded_responses']+=1
                        event('response_discarded',reason='paused_or_old_generation')
                    else:
                        ready=completed.result()
                        event('response_ready',index=ready['index'],remaining_actions=(len(chunk)-frame_index if chunk is not None else 0))
                if not paused and chunk is None and ready is not None:
                    result=ready;ready=None
                    try:
                        alignment=dict(skipped_prefix=0,alignment='stationary')
                        if args.disable_action_filters:
                            chunk=accept_unfiltered_chunk(result,generation)
                            alignment=dict(skipped_prefix=0,alignment='filters_disabled_horizon_prefix')
                        elif args.execution_mode=='async' and result['prefetched']:
                            stitch=stitch_continuous_chunk if args.async_alignment=='continuous' else stitch_async_chunk
                            options={'corridor_arm_degrees':args.alignment_corridor_deg} if args.async_alignment=='continuous' else {}
                            chunk,alignment=stitch(result,now,observed,generation,guard.directions,history,**options)
                        else:chunk=accept_chunk(result,now,observed,generation)
                        predicted_action_count=len(chunk)
                        remaining=args.execution_horizon
                        chunk=chunk[:min(args.execution_horizon,remaining)].copy()
                        report['planned_tail_actions']+=predicted_action_count-len(chunk)
                        frame_index=0;rejected_consecutive=0;active_query=result['index'];chunk_just_started=True
                        smoother=(ChunkSmoother(guard.previous,guard.directions,guard.limits,
                                  [args.arm_speed_deg_s]*6+[args.gripper_speed_deg_s],
                                  [args.arm_accel_deg_s2]*6+[args.gripper_accel_deg_s2],chunk)
                                  if args.smooth_actions else None)
                        source_offset=alignment['skipped_prefix']
                        report['skipped_prefix_actions']+=source_offset
                        report['aligned_chunks']+=int(alignment['alignment'] in ('measured_path_suffix','continuous_measured_suffix'))
                        event('chunk_accepted',index=active_query,age=now-result['captured_monotonic'],
                              action_count=len(chunk),predicted_action_count=predicted_action_count,
                              planned_tail_actions=predicted_action_count-len(chunk),
                              planned_motion_seconds=(smoother.duration if smoother else len(chunk)/30),
                              smoothing_fit=(smoother.summary if smoother else None),**alignment)
                    except ValueError as exc:
                        report['rejected_queries']+=1;rejected_consecutive+=1
                        settle_until=now if args.async_alignment=='continuous' else now+.15
                        event('chunk_rejected',reason=str(exc),index=result['index'])
                        if rejected_consecutive>=3:
                            raise RuntimeError('Three late or changed-state responses')
                phase='hold' if paused else ('policy' if chunk is not None else 'waiting_for_inference')
                raw=chunk[frame_index] if phase=='policy' else hold_target/guard.directions
                source_action_index=source_offset+frame_index if phase=='policy' else None
                executed=raw; smoothing_record={}; waypoint_complete=True
                if phase=='policy' and smoother is not None:
                    executed,smoothing_record=smoother.step(dt)
                    source_action_index=source_offset+smoothing_record['curve_segment_index']
                    raw=chunk[smoothing_record['curve_segment_index']]
                    waypoint_complete=smoothing_record['waypoint_complete']
                commands,record=guard.apply(executed,observed,dt)
                if smoothing_record:
                    record.update(smoothing_record)
                    record['target_processing']='continuous_chunk_quintic'
                    record['raw_physical']=(np.asarray(raw)*guard.directions).tolist()
                    record['clipped']=smoothing_record['model_target_clipped']
                    if smoothing_record['chunk_complete']:
                        # Validate before sending, independently of the smoother.
                        endpoint=np.clip(chunk[-1]*guard.directions,*guard.limits.T)
                        error=np.asarray(record['sent_physical'])-endpoint
                        if not np.all(np.abs(error)<=1e-7):
                            raise RuntimeError('Smoothed chunk endpoint mismatch; refusing altered final target')
                        record['endpoint_contract_verified']=True
                        record['endpoint_error_deg']=error.tolist()
                tick_timing['planning_done_monotonic']=time.monotonic()
                if time.monotonic()>=recording_deadline:
                    finish('time_limit','timeout')
                    break
                tick_stage='driver_send'
                sent=robot.send_action(commands)
                tick_timing['driver_send_done_monotonic']=time.monotonic()
                tick_stage='post_send'
                if not np.allclose([sent[j+'.pos'] for j in JOINTS],record['sent_physical'],atol=1e-5,rtol=0):
                    raise RuntimeError('Driver changed the validated physical command')
                # This is the driver's returned target, not an arrival ACK.
                record['driver_target_physical']=[sent[j+'.pos'] for j in JOINTS]
                record['feedback_before_send']=True
                sent_at=time.monotonic()
                if display:display.publish(images,observed,sent)
                if phase=='policy' and chunk_just_started:
                    event('chunk_started',index=active_query,first_action_sent_monotonic=sent_at)
                    chunk_just_started=False
                can_prefetch=(args.execution_mode=='async' and chunk is not None
                              and frame_index+1>=max(1,min(args.prefetch_after_actions,len(chunk))))
                fresh_after_execution=(observation_after is None or
                    frame['captured_monotonic']-frame.get('receive_duration',0)>=observation_after)
                if (not paused and (chunk is None or can_prefetch) and pending is None and ready is None
                        and now>=settle_until and fresh_after_execution):
                    packet=(images,frame,observed.copy(),dict(status),control_sequence,can_prefetch)
                    pending_generation=generation
                    pending=pool.submit(infer,query_index,generation,packet=packet)
                    report['prefetched_queries']+=int(can_prefetch)
                    event('query_submitted',index=query_index,prefetched=can_prefetch,
                          after_action_sent_monotonic=sent_at,capture_sequence=control_sequence,
                          remaining_actions=(len(chunk)-frame_index-1 if chunk is not None else 0))
                    query_index+=1
                if phase=='policy':
                    report['policy_commands']+=1;clipped+=np.array(record['clipped'],dtype=int)
                    if smoother is not None:
                        completed_now=len(smoothing_record['completed_waypoint_indices'])
                        frame_index=smoothing_record['completed_waypoints_total']
                        report['source_actions_completed']+=completed_now
                    elif waypoint_complete:
                        frame_index+=1;report['source_actions_completed']+=1
                    if frame_index==len(chunk):
                        event('chunk_completed',index=active_query,executed_original_actions=frame_index,
                              predicted_action_count=predicted_action_count,
                              planned_tail_actions=predicted_action_count-frame_index,
                              last_action_sent_monotonic=sent_at)
                        observation_after=sent_at
                        chunk=None;hold_target=guard.previous.copy()
                        # The acquisition-start gate below already requires a
                        # fresh observation after the last target was sent.
                        settle_until=now
                tick_timing['post_send_done_monotonic']=time.monotonic()
                tick_stage='command_log'
                log.append('commands',dict(monotonic=now,elapsed=now-started,dt=dt,phase=phase,
                    control_timing=dict(tick_timing),
                    control_sequence=control_sequence,observation_monotonic=observed_at,camera=dict(frame),
                    query_index=(active_query if phase=='policy' else None),
                    source_action_index=source_action_index,
                    observed=observed.tolist(),raw_recorded_command=np.asarray(raw).tolist(),
                    executed_recorded_command=[commands[j+'.pos'] for j in JOINTS],**record,**status))
                tick_timing['command_log_done_monotonic']=time.monotonic()
                previous_tick_timing=tick_timing
            except Exception as exc:
                message=type(exc).__name__+': '+str(exc)
                tick_timing['fault_monotonic']=time.monotonic()
                try:event('control_loop_fault',reason=message,stage=tick_stage,
                          current_tick_timing=tick_timing,previous_tick_timing=previous_tick_timing)
                except OSError:pass
                report['errors'].append(message);finish(message,'fault')
                break
        report['episode_elapsed_s']=time.monotonic()-started
        report['clipped_policy_frames_per_joint']=clipped.tolist()
    except EpisodeInterrupted as exc:
        report['outcome']='aborted';report['stop_signal']=signal.Signals(exc.signum).name
        event('stop_requested',reason=report['stop_signal'],outcome='aborted')
    except BaseException as exc:
        report['errors'].append(type(exc).__name__+': '+str(exc));report['outcome']='fault'
        print(report['errors'][-1],flush=True)
    finally:
        shutting_down=True
        report['stop_outcome']=report['outcome']
        # Close the capture gates before homing; keep cameras/preview alive.
        # Media flushing remains after the robot has safely returned home.
        stopped=time.monotonic()
        if recording_deadline is not None:stopped=min(stopped,recording_deadline)
        for name,recorder in (('camera',camera),('overview',overview)):
            if recorder is not None:
                try:recorder.stop_recording(stopped)
                except Exception as exc:report['errors'].append(f'{name} recording stop: {exc}')
        if started is not None:
            report['recording']['stop_monotonic']=stopped
            report['recording']['elapsed_s']=max(0.,stopped-started)
            try:event('recording_stopped',**report['recording'])
            except OSError:pass
        cancel_query.set()
        try:event('shutdown_started',outcome=report['outcome'])
        except OSError:pass
        if started is not None:
            finished=time.monotonic();report['episode_elapsed_s']=finished-started
            report['communication_retry_seconds']=retry_seconds(finished)
            report['episode_active_elapsed_s']=max(0.,finished-started-report['communication_retry_seconds'])
            report['communication_retry_attempts']=retry_clock['attempts']
        if clipped is not None:report['clipped_policy_frames_per_joint']=clipped.tolist()
        if pending is not None:
            pending.cancel()
            report['discarded_responses']=report.get('discarded_responses',0)+1
            event('response_discarded',reason='shutdown')
        cleanup=[]
        def cleanup_call(name,call):
            try:return call()
            except BaseException as exc:
                report['errors'].append(f'{name}: {type(exc).__name__}: {exc}')
                report['outcome']='fault'
        if h and all_motors_enabled and monitor:
            report['shutdown_feedback']=cleanup_call('shutdown_feedback',lambda:
                prepare_shutdown_feedback(h.robot,monitor,event,
                    hold=lambda state:h.robot.send_action(holding_commands())))
        fault_reason=motor_fault_reason(h.robot,monitor) if h else None
        if fault_reason:
            report['outcome']='fault'
            report['auto_reset']=dict(requested=False,reason='motor_feedback_fault',detail=fault_reason)
            if fault_reason not in report['errors']:report['errors'].append(fault_reason)
            shutdown_console('电机或反馈故障已锁存，跳过回零并发送失能指令；请检查故障记录。')
        elif h and all_motors_enabled:
            shutdown_console('推理已停止，正在调用原生两阶段回零及夹爪收零并断连；完成后直接退出。')
            reset=cleanup_call('auto_reset',lambda:disconnect_with_reset(h.robot,event))
            report['auto_reset']=reset
            if reset and reset.get('disconnected'):
                cleanup=[dict(motor=name,disabled=bool(h.config.disable_torque_on_disconnect)) for name in reversed(enabled)]
            if not reset or not reset['ok']:
                report['outcome']='fault'
                report['errors'].append('Driver automatic reset/disconnect did not complete successfully')
                shutdown_console('自动回零或断连失败，请检查驱动错误日志。')
            else:
                shutdown_console('原生两阶段回零及夹爪收零流程和断连已完成。')
                cleanup=[dict(motor=name,disabled=bool(h.config.disable_torque_on_disconnect)) for name in reversed(enabled)]
        else:
            report['auto_reset']=dict(requested=False,reason='motors_not_fully_enabled')
        # Every exit releases attempted motors, including a failed return.
        # Never leave an unmonitored enabled arm behind after closing CAN.
        if h and h.robot.is_connected:
            for name in reversed(enabled):
                try:h.robot.motors[name].disable();cleanup.append(dict(motor=name,disabled=True))
                except Exception as exc:cleanup.append(dict(motor=name,disabled=False,error=str(exc)))
        # Reset starts before waiting for an in-flight HTTP request; workers never command motors.
        if pool:
            cleanup_call('worker_transport',lambda:pool.submit(close_transport))
            cleanup_call('inference_worker',lambda:pool.shutdown(wait=True,cancel_futures=False))
        cleanup_call('transport',close_transport)
        if camera:
            cleanup_call('camera',camera.close)
            report['primary_recording']=dict(error=getattr(camera,'error',None))
        if monitor:cleanup_call('feedback_monitor',monitor.close)
        if h:cleanup_call('hardware',h.close)
        if overview:report['recording_camera']=overview.close()
        if display:report['display']=display.close()
        if terminal is not None:cleanup_call('terminal',lambda:termios.tcsetattr(sys.stdin,termios.TCSADRAIN,terminal))
        if any(not item['disabled'] for item in cleanup):
            report['outcome']='fault';report['errors'].append('One or more motor disable commands failed')
        if args.save_wam_video:
            from wam_video import render_rollout
            try:
                report['wam_video']=render_rollout(out,fps=args.wam_video_fps)
                event('wam_video_saved',**report['wam_video'])
            except Exception as exc:
                report['wam_video']=dict(saved=False,error=str(exc))
                event('wam_video_failed',error=str(exc))
        report.update(motor_cleanup=cleanup,finished_at=time.time())
        event('finished',outcome=report['outcome'])
        report['logging']=log.close()
        if report['logging']['error']:
            report['outcome']='fault';report['errors'].append(report['logging']['error'])
        if args.execute:
            demo=cleanup_call('demo_finalize',lambda:finalize_demo(out,report,report.get('recording'),
                dict(front='top.avi',side='wrist.avi',overview='overview.avi'),enabled=recording_options['enabled']))
            if demo and demo['status']=='invalid':
                report['outcome']='fault';report['errors'].append('Demo media validation failed; see demo.json')
        (out/'report.json').write_text(json.dumps(report,indent=2))
        lock_stack.close()
        shutdown_console(json.dumps(report,ensure_ascii=False))
        for sig,handler in previous_signals.items():signal.signal(sig,handler)
        if report['outcome']=='fault':raise SystemExit(1)


if __name__=='__main__':main()
