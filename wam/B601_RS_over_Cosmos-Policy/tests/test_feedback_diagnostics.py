"""Motor diagnostics use simulated feedback only; never open CAN or cameras."""
import math
from collections import deque
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feedback import FeedbackMonitor, enable_motor_with_diagnostics
from wire import JOINTS


class MotorDiagnosticsTests(unittest.TestCase):
    def test_enable_keeps_driver_error_and_adds_current_motor_degrees(self):
        motor=Mock()
        original=RuntimeError('gripper not at zero position')
        motor.enable.side_effect=original
        motor.robstride_get_param_f32.return_value=math.radians(-6.613984)
        with self.assertRaises(RuntimeError) as caught:
            enable_motor_with_diagnostics(SimpleNamespace(motors={'gripper':motor}),'gripper')
        self.assertIs(caught.exception.__cause__,original)
        self.assertIn('gripper not at zero position',str(caught.exception))
        self.assertIn('current_physical_deg=-6.614',str(caught.exception))
        motor.robstride_get_param_f32.assert_called_once_with(0x7019,80)

    def test_missing_or_nonfinite_angle_is_not_reported_as_zero(self):
        for reading in (TimeoutError('no response'),float('nan')):
            with self.subTest(reading=reading):
                motor=Mock();motor.enable.side_effect=RuntimeError('driver rejected enable')
                if isinstance(reading,Exception):motor.robstride_get_param_f32.side_effect=reading
                else:motor.robstride_get_param_f32.return_value=reading
                with self.assertRaisesRegex(RuntimeError,'current_physical_deg=unavailable'):
                    enable_motor_with_diagnostics(SimpleNamespace(motors={'gripper':motor}),'gripper')

    def test_successful_enable_has_no_extra_angle_check(self):
        motor=Mock()
        enable_motor_with_diagnostics(SimpleNamespace(motors={'gripper':motor}),'gripper')
        motor.enable.assert_called_once_with()
        motor.robstride_get_param_f32.assert_not_called()

    def test_feedback_fault_reports_gripper_degrees_and_reason(self):
        monitor=object.__new__(FeedbackMonitor)
        monitor.error=None;monitor.lock=threading.Lock()
        monitor.event=None;monitor.raw_frames=deque(maxlen=512)
        monitor.last_states=();monitor.fault_recorded=False
        monitor.latest={i:(time.time(),0) for i in range(1,8)}
        motors={name:Mock() for name in JOINTS}
        for motor in motors.values():
            motor.get_state.return_value=SimpleNamespace(pos=0.,status_code=0,t_mos=30.)
        motors['gripper'].get_state.return_value=SimpleNamespace(
            pos=math.radians(31.048),status_code=1,t_mos=70.)
        monitor.latest[7]=(time.time(),4)
        monitor.robot=SimpleNamespace(motors=motors,bus=Mock())
        with self.assertRaises(RuntimeError) as caught:monitor.snapshot()
        for text in ('gripper: current_physical_deg=31.048','status_code=1',
                     'temperature_c=70.0','fault_flags=4'):
            self.assertIn(text,str(caught.exception))

    def test_robstride_uint16_sentinel_fails_closed(self):
        from feedback import check_temperatures, MotorFeedbackError
        temps = {name: 35.0 for name in JOINTS}
        check_temperatures(temps)
        temps['shoulder_lift'] = 6533.6
        with self.assertRaises(MotorFeedbackError):
            check_temperatures(temps)
        temps['shoulder_lift'] = 65.0
        with self.assertRaises(MotorFeedbackError):
            check_temperatures(temps)


if __name__=='__main__':unittest.main()
