"""Run the installed B601 calibration without enabling motors first."""
import argparse
import fcntl
import hashlib
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig


class CalibrationOnlyFollower(SeeedB601RSFollower):
    def configure(self):
        # Calibration needs communication with disabled motors, not MIT enable.
        self.bus.disable_all()


def backup_calibration(robot, root):
    source = robot.calibration_fpath
    if not source.exists():
        return None
    directory = root / 'backups' / 'calibration' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True, exist_ok=False)
    destination = directory / source.name
    before = source.read_bytes()
    shutil.copy2(source, destination)
    if destination.read_bytes() != before or source.read_bytes() != before:
        raise RuntimeError('Calibration backup verification failed')
    (directory / 'backup_info.json').write_text(json.dumps({
        'source': str(source), 'backup': str(destination),
        'sha256': hashlib.sha256(before).hexdigest(),
        'backed_up_at': datetime.now().astimezone().isoformat(),
        'verified_identical': True,
    }, indent=2) + '\n')
    return destination


def run_calibration(robot):
    # Even an interrupted connect/calibrate must not trigger a return-to-zero move.
    robot._skip_safe_zero_on_disconnect = True
    try:
        robot.connect(calibrate=False)
        robot.calibrate()  # Installed LeRobot implementation and its own prompts.
    finally:
        robot._skip_safe_zero_on_disconnect = True
        if robot.is_connected:
            robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='can0')
    parser.add_argument('--robot-id', default='follower1')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error('Run in the on-site operator terminal; calibration requires interactive pose confirmation.')
    logging.basicConfig(level=logging.INFO)
    root = Path(__file__).resolve().parents[2]
    from session_lock import resolve_can_lock_path
    can_lock_path = resolve_can_lock_path(args.port)
    can_lock_path.parent.mkdir(parents=True, exist_ok=True)
    with (root / 'control.lock').open('a') as lock, can_lock_path.open('a') as can_lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(can_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another B601 process currently holds the CAN/control lock; stop it before calibration.')
        robot = CalibrationOnlyFollower(SeeedB601RSFollowerConfig(
            port=args.port, can_adapter='socketcan', id=args.robot_id,
            cameras={}, disable_torque_on_disconnect=True,
        ))
        backup = backup_calibration(robot, root)
        print(f'Calibration backup: {backup or "no existing file"}', flush=True)
        print('This calibrates ALL seven follower motors using the installed LeRobot routine.', flush=True)
        print('Support the arm: motors stay disabled. Place the entire arm at its defined mechanical zero pose and close the gripper.', flush=True)
        print("At the existing-file prompt, enter c to recalibrate; Enter alone reuses the old file.", flush=True)
        print('Confirm the subsequent native pose prompt only when ALL joints are correctly positioned.', flush=True)
        run_calibration(robot)


if __name__ == '__main__':
    main()
