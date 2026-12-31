"""Standalone existing-zero / perturbed initialization; never queries a policy."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from robot_init import add_arguments,validate_options,sample_plan,move_after_home
from startup_home import home_before_policy
from shutdown import EpisodeInterrupted
from feedback import FeedbackMonitor,enable_motor_with_diagnostics,motor_fault_reason
from episode_guard import EpisodeGuard
from wire import JOINTS


def execute(options,output,hardware_factory=None):
    """Reuse the client's movement/cleanup implementation and return its report."""
    if hardware_factory is None:
        from client import ReadOnlyHardware
        hardware_factory=ReadOnlyHardware
    options=validate_options(options)
    from session_lock import resolve_can_lock_path
    can_lock_path=resolve_can_lock_path()
    can_lock_path.parent.mkdir(parents=True,exist_ok=True)
    locks=[(ROOT/name).open('a') for name in ('session.lock','control.lock')] + [can_lock_path.open('a')]
    h=monitor=None;enabled=[];all_enabled=False;previous={}
    report=dict(outcome='not_started',policy_queries=0,calibration_written=False,options=options,errors=[])
    try:
        for lock in locks:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.mkdir(parents=True,exist_ok=False)
        with (output/'events.jsonl').open('w',buffering=1) as log:
            def event(kind,**data):
                log.write(json.dumps(dict(kind=kind,time=time.time(),monotonic=time.monotonic(),**data))+'\n')
            def stop(sig,frame):raise EpisodeInterrupted(sig)
            try:
                for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                    previous[sig]=signal.signal(sig,stop)
                h=hardware_factory();robot=h.robot;monitor=FeedbackMonitor(robot)
                monitor.event=event
                initial,status=monitor.refresh_disabled()
                report['before_physical']=initial.tolist()
                guard=EpisodeGuard(h.config,initial)
                plan=sample_plan(h.config,options) if options['robot_init'] else None
                for motor in robot.motors.values():
                    if hasattr(motor, 'ensure_mode'):
                        from motorbridge import Mode
                        motor.ensure_mode(Mode.MIT)
                command=dict(zip((j+'.pos' for j in JOINTS),(guard.previous/guard.directions).tolist()))
                robot.send_action(command)
                for name in JOINTS:
                    enabled.append(name);enable_motor_with_diagnostics(robot,name);robot.send_action(command)
                all_enabled=True
                report['startup_home']={}
                state=home_before_policy(robot,monitor,event,report['startup_home'])
                if plan and report['startup_home'].get('limited'):
                    report['robot_init']=dict(enabled=False,reason='startup_home_limited')
                    plan=None
                if plan:
                    report['robot_init']={}
                    state=move_after_home(robot,monitor,event,report['robot_init'],plan)
                    target=plan['target_physical_deg']
                elif report['startup_home'].get('limited'):
                    target=getattr(robot, '_homing_last_target', None)
                    target=(state if target is None else target).tolist()
                else:target=[0.]*7
                report.update(outcome='holding',initial_physical=state.tolist(),target_physical=target)
                (output/'report.json').write_text(json.dumps(report,indent=2))
                print('初始化指令完成；实际角度 deg:',state.tolist(),flush=True)
                print('持续保持，无时间限制。Ctrl+C 退出：保留电机使能和最后目标，不回零、不主动卸力。',flush=True)
                while True:
                    monitor.snapshot()
                    if getattr(robot,'_emergency_disable_requested',False):raise RuntimeError('Native motor guard requested stop')
                    robot.send_action({j+'.pos':float(q/guard.directions[i]) for i,(j,q) in enumerate(zip(JOINTS,target))})
                    if getattr(robot,'_emergency_disable_requested',False):raise RuntimeError('Native motor guard requested stop')
                    time.sleep(1/30)
            except EpisodeInterrupted as exc:
                report.update(outcome='interrupted',stop_signal=exc.signum)
            except BaseException as exc:
                report['outcome']='fault';report['errors'].append(type(exc).__name__+': '+str(exc))
            finally:
                for sig in previous:signal.signal(sig,signal.SIG_IGN)
                fault_reason=motor_fault_reason(h.robot,monitor) if h else None
                if fault_reason:
                    report['outcome']='fault'
                    if fault_reason not in report['errors']:report['errors'].append(fault_reason)
                # Normal operator exit must not call robot.disconnect(): the
                # native implementation homes and disables motors. ReadOnlyHardware
                # closes camera/CAN handles without sending reset/disable commands.
                keep_enabled=(all_enabled and report['outcome']=='interrupted' and not report['errors']
                              and not report.get('startup_home',{}).get('limited'))
                report['auto_reset']=dict(requested=False,reason='standalone_tool_no_exit_homing')
                report['exit_motor_handling']=dict(preserve_enable_requested=keep_enabled,
                    last_target_preserved=keep_enabled,disable_commands_sent=[],
                    method='close_io_without_motion_commands' if keep_enabled else 'fault_or_partial_enable_cleanup')
                # Hardware faults retain the existing disable cleanup. Never
                # re-enable motors after a native emergency stop.
                if h and h.robot.is_connected and not keep_enabled:
                    for name in reversed(enabled):
                        try:
                            h.robot.motors[name].disable()
                            report['exit_motor_handling']['disable_commands_sent'].append(name)
                        except Exception as exc:report['errors'].append('disable '+name+': '+str(exc))
                for name,item in (('feedback',monitor),('hardware',h)):
                    if item:
                        try:item.close()
                        except Exception as exc:report['errors'].append(name+': '+str(exc))
                if report['errors']:report['outcome']='fault'
                (output/'report.json').write_text(json.dumps(report,indent=2))
                print('Log:',output,'outcome:',report['outcome'],'errors:',report['errors'],flush=True)
    finally:
        for sig,handler in previous.items():signal.signal(sig,handler)
        for lock in locks:lock.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.set_defaults(robot_init_radius_rad=.5)
    parser.add_argument('--radius-rad',dest='robot_init_radius_rad',type=float,default=argparse.SUPPRESS)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--print-config',action='store_true',help='Preview targets without opening motors or cameras')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    try:
        options=validate_options(vars(args))
    except ValueError as exc:parser.error(str(exc))
    if args.print_config:
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
        cfg=SeeedB601RSFollowerConfig(port='can0',can_adapter='socketcan',id='follower1',cameras={})
        print(json.dumps(dict(plan=sample_plan(cfg,options),hold_until_interrupt=True,exit_behavior="keep_enabled_no_home"),indent=2));return
    if not args.execute:parser.error('Use --print-config for preview or --execute for movement')
    if not sys.stdin.isatty():parser.error('Run --execute in the on-site operator terminal')
    output=(args.output or ROOT.parent/'rollouts/cosmos-policy'/('robot_init_'+time.strftime('%Y%m%d_%H%M%S'))).expanduser().resolve()
    report=execute(options,output)
    if report['errors']:raise SystemExit(1)


if __name__=='__main__':main()
