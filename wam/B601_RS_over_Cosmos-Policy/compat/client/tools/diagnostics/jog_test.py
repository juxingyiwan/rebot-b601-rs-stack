import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
"""Supervised controller check: wrist_roll +2 motor degrees and return."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
from PIL import Image
from client import ReadOnlyHardware
from feedback import FeedbackMonitor
from tools.diagnostics.safety import ActionGuard
from wire import JOINTS


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    p.add_argument('--output',required=True)
    args=p.parse_args()
    if not args.execute:raise SystemExit('Explicit --execute required')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    from session_lock import resolve_can_lock_path
    can_lock_path=resolve_can_lock_path()
    can_lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock_stack=ExitStack()
    try:
        lock=lock_stack.enter_context((PROJECT_ROOT/'control.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock,lock,fcntl.LOCK_UN)
        can_lock=lock_stack.enter_context(can_lock_path.open('a'))
        fcntl.flock(can_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock,can_lock,fcntl.LOCK_UN)
    except BaseException:
        lock_stack.close()
        raise
    (out/'process.pid').write_text(str(os.getpid()))
    h=monitor=None;enabled=[];rows=[]
    result={'completed':False,'kind':'driver_only_wrist_roll_jog','model_used':False,'target_delta_deg':2.,'max_command_speed_deg_s':2.}
    def interrupt(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupt)
    stream=(out/'commands.jsonl').open('w',buffering=1)
    try:
        h=ReadOnlyHardware();robot=h.robot
        monitor=FeedbackMonitor(robot)
        initial,_=monitor.refresh_disabled()
        result['initial_physical']=initial.tolist()
        # Base yaw does not load the resting shoulder/elbow. Keep those at zero.
        if abs(initial[0])>10 or np.max(np.abs(initial[1:6]))>3 or abs(initial[6])>3:
            raise RuntimeError('Wrist jog requires the inspected resting pose')
        for motor in robot.motors.values():
            if hasattr(motor, 'ensure_mode'):
                from motorbridge import Mode
                motor.ensure_mode(Mode.MIT)
        images,_=h.read_images()
        Image.fromarray(images[0]).save(out/'before_top.png')
        guard=ActionGuard(h.config,initial,speed=2.,excursion=3.)
        hold_physical=guard.previous.copy()
        hold=dict(zip((k+'.pos' for k in JOINTS),(hold_physical/guard.directions).tolist()))
        current,_=monitor.refresh_disabled()
        if np.max(np.abs(current-initial))>.5:raise RuntimeError('Start pose moved')
        robot.send_action(hold)
        for name in JOINTS:
            enabled.append(name)
            robot.motors[name].enable()
            robot.send_action(hold)
        start=time.monotonic();previous=start-1/30;deadline=start
        target=hold_physical.copy();target[5]+=2.
        for phase,physical,count in [('settle',hold_physical,15),('out',target,35),('hold',target,15),('return',hold_physical,35),('settle_end',hold_physical,15)]:
            for index in range(count):
                time.sleep(max(0,deadline-time.monotonic()))
                now=time.monotonic();dt=now-previous;previous=now;deadline=now+1/30
                if now-start>8 or (out/'STOP').exists():raise RuntimeError('Runtime/stop guard')
                observed,status=monitor.snapshot()
                commands,g=guard.apply(physical/guard.directions,observed,dt)
                sent=robot.send_action(commands)
                actual=[sent[k+'.pos'] for k in JOINTS]
                if not np.allclose(actual,g['limited_physical'],atol=1e-5):raise RuntimeError('Driver mapping mismatch')
                row=dict(time=now,dt=dt,phase=phase,observed=observed.tolist(),sent_physical=actual,**status)
                rows.append(row);stream.write(json.dumps(row)+'\n')
        final,status=monitor.snapshot()
        observed=np.array([r['observed'] for r in rows])
        excursion=np.max(observed[:,5]-initial[5])
        result.update(final_physical_before_disable=final.tolist(),actual_wrist_outward_deg=float(excursion),
                      wrist_return_error_deg=float(abs(final[5]-initial[5])),max_observed_excursion_deg=np.max(np.abs(observed-initial),axis=0).tolist(),
                      median_tick_s=float(np.median([r['dt'] for r in rows])),max_tick_s=max(r['dt'] for r in rows),
                      command_count=len(rows),status=status)
        result['completed']=bool(excursion>1 and abs(final[5]-initial[5])<.5)
        if not result['completed']:result['error']='Observed motion/return did not meet acceptance bounds'
    except BaseException as e:
        result['error']=type(e).__name__+': '+str(e)
    finally:
        cleanup=[]
        if h:
            for name in reversed(enabled):
                try:h.robot.motors[name].disable();cleanup.append({'motor':name,'disabled':True})
                except Exception as e:cleanup.append({'motor':name,'disabled':False,'error':str(e)})
            if monitor:
                try:
                    final_disabled,status=monitor.refresh_disabled()
                    result['final_disabled_physical']=final_disabled.tolist()
                    result['final_mode_states']={name:(m.get_state().arbitration_id>>22)&3 for name,m in h.robot.motors.items()}
                except Exception as e:result['post_disable_error']=str(e)
            try:
                for _ in range(4):images,_=h.read_images()
                Image.fromarray(images[0]).save(out/'after_top.png')
            except Exception:pass
            for motor in h.robot.motors.values():
                try:motor.robstride_set_active_report(False)
                except Exception:pass
        if monitor:monitor.close()
        if h:h.close()
        stream.close();lock_stack.close()
        result['cleanup']=cleanup;result['recorded_commands']=len(rows)
        (out/'report.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
    if not result['completed'] or any(not r['disabled'] for r in result['cleanup']):raise SystemExit(1)


if __name__=='__main__':main()
