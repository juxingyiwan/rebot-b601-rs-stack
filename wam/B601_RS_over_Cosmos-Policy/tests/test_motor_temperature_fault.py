"""Thermal guards and episode cleanup on fake hardware; never open CAN."""
from collections import deque
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feedback import (FeedbackMonitor, MotorFeedbackError, MotorTemperatureGuard,
                      RAW_FRAME_LIMIT, check_temperatures, motor_fault_reason)
from shutdown import disconnect_with_reset
from wire import JOINTS


def fake_monitor(event=None):
    monitor = object.__new__(FeedbackMonitor)
    monitor.error = None
    monitor.event = event
    monitor.lock = threading.Lock()
    monitor.latest = {i: (time.time(), 0) for i in range(1, 8)}
    monitor.raw_frames = deque(maxlen=RAW_FRAME_LIMIT)
    monitor.last_states = ()
    monitor.fault_recorded = False
    motors = {name: Mock() for name in JOINTS}
    for motor in motors.values():
        motor.get_state.return_value = SimpleNamespace(pos=0., status_code=0, t_mos=30.)
    monitor.robot = SimpleNamespace(motors=motors, bus=Mock())
    monitor.robot._feedback_monitor = monitor
    return monitor


class ThermalTests(unittest.TestCase):
    def test_invalid_or_hot_sample_is_not_discarded(self):
        check_temperatures({'shoulder_lift': 64.9})
        for value in (65., 100., 6537.6, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(MotorFeedbackError):
                check_temperatures({'shoulder_lift': value})

    def test_can_trace_is_bounded_raw_and_written_once(self):
        events = []
        monitor = fake_monitor(lambda kind, **kw: events.append((kind, kw)))
        for sequence in range(600):
            monitor._receive(SimpleNamespace(timestamp=sequence, arbitration_id=0x020002FD,
                is_rx=True, is_extended_id=True, is_error_frame=False, is_remote_frame=False, dlc=8,
                data=bytes.fromhex('7ffd802b7fff0154')))
        monitor.last_states = (SimpleNamespace(t_mos=float('nan')),)
        monitor.record_fault('thermal', native_temperatures={'shoulder_lift': 6537.6})
        monitor.record_fault('later fault')
        self.assertEqual(len(events), 1)
        kind, data = events[0]
        self.assertEqual(kind, 'motor_feedback_fault')
        self.assertEqual(len(data['recent_can_frames']), 512)
        self.assertEqual(data['recent_can_frames'][0]['timestamp'], 88)
        self.assertEqual(data['recent_can_frames'][-1]['data_hex'], '7ffd802b7fff0154')
        self.assertEqual(data['native_temperatures_c']['shoulder_lift'], 6537.6)
        self.assertEqual(data['last_snapshot_states'][JOINTS[0]]['t_mos'], 'nan')
        json.dumps(data, allow_nan=False)

    def test_feedback_fault_remains_latched_after_good_sample(self):
        monitor = fake_monitor()
        state = monitor.robot.motors['shoulder_lift'].get_state.return_value
        state.t_mos = 6537.6
        with self.assertRaises(MotorFeedbackError):
            monitor.snapshot()
        state.t_mos = 34.
        with self.assertRaises(MotorFeedbackError):
            monitor.snapshot()
        with self.assertRaises(MotorFeedbackError):
            monitor.refresh_disabled()
        monitor.robot.motors['shoulder_lift'].robstride_set_active_report.assert_not_called()
        self.assertIn('6537.6', motor_fault_reason(monitor.robot))

    def test_nonfinite_feedback_temperature_is_a_fault(self):
        for value in (float('nan'), float('inf')):
            monitor = fake_monitor()
            monitor.robot.motors['shoulder_lift'].get_state.return_value.t_mos = value
            with self.subTest(value=value), self.assertRaises(MotorFeedbackError):
                monitor.snapshot()

    def test_valid_feedback_reports_each_motor_temperature(self):
        monitor = fake_monitor()
        _, status = monitor.snapshot()
        self.assertEqual(status['motor_temperature_c'], dict.fromkeys(JOINTS, 30.))
        self.assertIsNone(motor_fault_reason(monitor.robot))

    def test_can_error_cannot_be_cleared_by_next_frame(self):
        monitor = fake_monitor()
        frame = SimpleNamespace(timestamp=time.time(), arbitration_id=0x020002FD,
            is_rx=True, is_extended_id=True, is_error_frame=True, is_remote_frame=False, dlc=8, data=bytes(8))
        monitor._receive(frame)
        frame.is_error_frame = False
        monitor._receive(frame)
        with self.assertRaisesRegex(MotorFeedbackError, 'CAN error frame'):
            monitor.snapshot()

    def test_logging_failure_does_not_mask_motor_fault(self):
        writer = Mock(side_effect=OSError('disk full'))
        monitor = fake_monitor(writer)
        monitor.robot.motors['shoulder_lift'].get_state.return_value.t_mos = 65.
        with self.assertRaisesRegex(MotorFeedbackError, 'temperature_c=65.0'):
            monitor.snapshot()
        self.assertTrue(motor_fault_reason(monitor.robot))
        writer.assert_called_once()

    def test_latched_fault_never_enters_native_disconnect(self):
        robot = SimpleNamespace(_motor_fault_reason='thermal', is_connected=True, disconnect=Mock())
        result = disconnect_with_reset(robot, Mock())
        self.assertFalse(result['requested'])
        self.assertFalse(result['ok'])
        robot.disconnect.assert_not_called()

    def test_actual_driver_temperature_check_cannot_raise_operator_interrupt(self):
        from lerobot_robot_seeed_b601 import SeeedB601RSFollower as Native
        from test_native_driver_contract import FakeDriver

        class Driver(FakeDriver):
            _read_motor_temperatures = Native._read_motor_temperatures
            _check_motor_temperatures = Native._check_motor_temperatures
            send_action = Native.send_action
            safe_zero = Mock()

        class Guarded(MotorTemperatureGuard, Driver):
            pass

        for temperature in (65., 105., 6537.6, float('nan')):
            with self.subTest(temperature=temperature):
                robot = Guarded()
                for motor in robot.motors.values():
                    motor.state.t_mos = 30.
                robot.motors['shoulder_lift'].state.t_mos = temperature
                trace = fake_monitor(Mock())
                robot._feedback_monitor = trace
                with self.assertRaisesRegex(MotorFeedbackError, 'shoulder_lift: motor temperature'):
                    robot.send_action(dict.fromkeys((name+'.pos' for name in JOINTS), 0.))
                self.assertEqual(robot.calls, [])
                self.assertTrue(trace.fault_recorded)
                robot.motors['shoulder_lift'].state.t_mos = 34.
                with self.assertRaises(MotorFeedbackError):
                    robot.safe_zero(exit_on_complete=False)
                Driver.safe_zero.assert_not_called()
                robot._in_safe_zero = True
                with self.assertRaises(MotorFeedbackError):
                    robot.send_action({})


class ThermalEpisodeTests(unittest.TestCase):
    def test_both_temperature_fault_sources_disable_without_reset(self):
        for case in ('feedback_temperature_fault', 'native_temperature_fault'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)/'episode'
                master, slave = pty.openpty()
                try:
                    result = subprocess.run([sys.executable, '-u', str(ROOT/'tests/test_episode_loop.py'),
                        'child', case, str(output)], stdin=slave, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, timeout=30)
                finally:
                    os.close(slave)
                    os.close(master)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertTrue((output/'SIMULATED_HARDWARE_ONLY').is_file(), result.stdout)
                report = json.loads((output/'report.json').read_text())
                self.assertEqual(report['outcome'], 'fault')
                self.assertEqual(report['auto_reset']['reason'], 'motor_feedback_fault')
                self.assertFalse(report['auto_reset']['requested'])
                self.assertEqual(len(report['motor_cleanup']), 7)
                self.assertTrue(all(item['disabled'] for item in report['motor_cleanup']))
                self.assertNotIn('SIM_RESET_STARTED', result.stdout)


if __name__ == '__main__':
    unittest.main()
