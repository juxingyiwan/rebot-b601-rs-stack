import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
"""Two supervised v0 chunks near the initial pose, then return to the start."""
import argparse
from runtime_config import load_profile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import fcntl
import os
import signal
import time
from pathlib import Path

import numpy as np
from PIL import Image
from client import ReadOnlyHardware, query
from feedback import FeedbackMonitor, enable_motor_with_diagnostics
from tools.diagnostics.safety import ActionGuard
from wire import JOINTS


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true", help="Enable the supervised short motion")
    mode.add_argument("--preflight", action="store_true", help="Full observation/inference check without motor enable or motion commands")
    parser.add_argument("--endpoint", default=load_profile()['endpoint'])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    from session_lock import resolve_can_lock_path
    can_lock_path = resolve_can_lock_path()
    can_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_stack = ExitStack()
    try:
        control_lock = lock_stack.enter_context((PROJECT_ROOT/"control.lock").open("a"))
        fcntl.flock(control_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock, control_lock, fcntl.LOCK_UN)
        can_lock = lock_stack.enter_context(can_lock_path.open("a"))
        fcntl.flock(can_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_stack.callback(fcntl.flock, can_lock, fcntl.LOCK_UN)
    except BaseException:
        lock_stack.close()
        raise
    (output/"process.pid").write_text(str(os.getpid()))
    hardware, monitor, executor = None, None, None
    enabled = []
    report = {"completed": False, "chunk_size": 16, "policy_chunks": 2,
              "control_hz": 30, "max_command_speed_deg_s": 2, "max_excursion_deg": 3,
              "gripper": "hold_initial", "timing": "hold position while awaiting inference"}
    records, queries = [], []
    log = (output/"commands.jsonl").open("w", buffering=1)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)

    try:
        hardware = ReadOnlyHardware()
        robot = hardware.robot
        monitor = FeedbackMonitor(robot)
        initial, _ = monitor.refresh_disabled()
        report["initial_physical"] = initial.tolist()
        print('Initial physical motor angles (deg): '+', '.join(
            f'{name}={value:.3f}' for name,value in zip(JOINTS,initial)),flush=True)
        for m in robot.motors.values():
            if hasattr(m, 'ensure_mode'):
                from motorbridge import Mode
                m.ensure_mode(Mode.MIT)
        guard = ActionGuard(hardware.config, initial)
        report["initial_physical"] = initial.tolist()

        def infer(index):
            for _ in range(4):
                images, skew = hardware.read_images()
            state, status = monitor.snapshot() if enabled else monitor.refresh_disabled()
            captured_monotonic = time.monotonic()
            obs = dict(primary_image=images[0], wrist_image=images[1], proprio=state)
            actions, result = query(args.endpoint, obs, time.time())
            np.savez(output/f"query_{index:02d}.npz", **obs, actions=actions)
            Image.fromarray(images[0]).save(output/f"query_{index:02d}_top.png")
            result.update(camera_grab_skew_seconds=skew, state=state.tolist(), **status)
            return actions, result, captured_monotonic

        actions, result, captured = infer(0)
        queries.append(result)
        if time.monotonic()-captured > 1.8:
            raise RuntimeError("First inference arrived too late")
        current, _ = monitor.refresh_disabled()
        if np.max(np.abs(current-initial)) > .5:
            raise RuntimeError("Robot moved before enabling")
        report["preflight_passed"] = True
        if args.preflight:
            report["mode"] = "preflight_only_no_enable_no_action"
            return
        # Prime each arm's current target using the SAME calibrated LeRobot driver.
        hold = {k+".pos": float(v) for k,v in zip(JOINTS, guard.previous/guard.directions)}
        robot.send_action(hold)
        for name in JOINTS:
            enabled.append(name)  # Include the current motor if enable partially succeeds.
            enable_motor_with_diagnostics(robot, name)
            robot.send_action(hold)
        executor = ThreadPoolExecutor(max_workers=1)
        previous_tick = time.monotonic()-1/30
        deadline = time.monotonic()
        movement_start = time.monotonic()

        def tick(raw, phase, chunk=None, frame=None):
            nonlocal previous_tick, deadline
            remaining = deadline-time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            now = time.monotonic()
            dt = now-previous_tick
            previous_tick = now
            deadline = now+1/30
            if (output/"STOP").exists():
                raise RuntimeError("Operator stop file detected")
            if now-movement_start > 10:
                raise RuntimeError("Short-test runtime exceeded")
            observed, status = monitor.snapshot()
            commands, guard_record = guard.apply(raw, observed, dt)
            sent = robot.send_action(commands)
            actual = [sent[k+".pos"] for k in JOINTS]
            if not np.allclose(actual, guard_record["limited_physical"], atol=1e-5):
                raise RuntimeError("Driver output differs from guarded physical command")
            record = dict(time=now, dt=dt, phase=phase, chunk=chunk, frame=frame,
                          observed=observed.tolist(), sent_physical=actual, **guard_record, **status)
            records.append(record)
            log.write(json.dumps(record)+"\n")

        for chunk in range(2):
            if time.monotonic()-captured > 1.8:
                raise RuntimeError("Action chunk expired before execution")
            for frame, raw in enumerate(actions):
                tick(raw, "policy", chunk, frame)
            if chunk == 0:
                pending = executor.submit(infer, 1)
                while not pending.done():
                    tick(guard.previous/guard.directions, "hold_waiting_for_inference")
                actions, result, captured = pending.result()
                queries.append(result)
                observed, _ = monitor.snapshot()
                if np.max(np.abs(observed-np.asarray(result["state"]))) > 1:
                    raise RuntimeError("Robot drifted while waiting for inference")
        # Return only along the bounded path to this run's initial pose.
        for _ in range(60):
            tick(np.clip(initial, *guard.limits.T)/guard.directions, "return_to_start")
        final, status = monitor.snapshot()
        report.update(completed=True, final_physical_before_disable=final.tolist(), final_status=status)
    except BaseException as exc:
        report["error"] = type(exc).__name__+": "+str(exc)
        print(json.dumps({"short_test_error": report["error"]}), flush=True)
    finally:
        # No built-in disconnect: it would trigger a larger staged safe_zero motion.
        cleanup = []
        if hardware is not None:
            for name in reversed(enabled):
                try:
                    hardware.robot.motors[name].disable()
                    cleanup.append({"motor": name, "disabled": True})
                except Exception as exc:
                    cleanup.append({"motor": name, "disabled": False, "error": str(exc)})
            for m in hardware.robot.motors.values():
                try:
                    m.robstride_set_active_report(False)
                except Exception:
                    pass
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if monitor is not None:
            monitor.close()
        if hardware is not None:
            hardware.close()
        log.close()
        lock_stack.close()
        report["motor_cleanup"] = cleanup
        report["queries"] = queries
        report["command_count"] = len(records)
        report["policy_command_count"] = sum(r["phase"]=="policy" for r in records)
        if records:
            observed = np.array([r["observed"] for r in records])
            report["max_observed_excursion_deg"] = np.max(np.abs(observed-np.array(report["initial_physical"])),axis=0).tolist()
            report["max_command_interval_s"] = max(r["dt"] for r in records)
            report["median_command_interval_s"] = float(np.median([r["dt"] for r in records]))
        (output/"report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k:v for k,v in report.items() if k!="queries"}), flush=True)
    if not report["completed"] or any(not r["disabled"] for r in report["motor_cleanup"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
