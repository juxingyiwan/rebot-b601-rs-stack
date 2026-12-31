"""Arrival regression tests with fake motors only; never open CAN or cameras."""
import logging
import unittest
from unittest.mock import patch

import numpy as np

from native_homing import NativeHome, HomingTimeout
from startup_home import home_before_policy
from tests import test_startup_home


class HomeDiagnosticsTests(unittest.TestCase):
    def fixed_feedback(self, arm, gripper):
        fixture = test_startup_home.StartupHomeTests()
        robot, monitor = fixture.make_robot(gripper=gripper)
        measured = np.array([arm, 0, 0, 0, 0, 0, gripper], dtype=float)
        monitor.snapshot = monitor.refresh_disabled = lambda: (measured.copy(), {})
        return fixture, robot, monitor

    def short_home(self, *args, **kwargs):
        original = NativeHome.__init__
        def initialize(home, *a, **kw):
            original(home, *a, **kw)
            home.shutdown_cfg.home_timeout_s = .2
            home.shutdown_cfg.settle_s = .01
        with patch.object(NativeHome, '__init__', initialize):
            return home_before_policy(*args, **kwargs)

    def test_zero_refinement_requires_convergence_and_retains_arm_limit(self):
        for phase in ('startup', 'shutdown'):
            for arm, gripper, accepted in [(.879, .4, True), (.879, 2.483, True),
                                           (0, 3.0, True), (0, 3.001, False), (5.001, 3.5, False)]:
                with self.subTest(phase=phase, arm=arm, gripper=gripper):
                    fixture, robot, monitor = self.fixed_feedback(arm, gripper)
                    report, events = {}, []
                    event = lambda kind, **row: events.append((kind, row))
                    if accepted:
                        actual = self.short_home(robot, monitor, event, report, phase=phase)
                        self.assertTrue(report['ok'])
                        self.assertEqual(actual[6], gripper)
                    else:
                        with self.assertRaises(HomingTimeout) as error:
                            self.short_home(robot, monitor, event, report, phase=phase)
                        context = error.exception.homing_context
                        self.assertEqual(report['homing_diagnostic'], context)
                        self.assertEqual(context['stage'], 'native_arm' if arm > 5 else 'verify_zero')
                        self.assertEqual(context['last_feedback']['outside_tolerance'],
                                         ['shoulder_pan', 'gripper'] if arm > 5 else ['gripper'])
                        self.assertEqual(context['last_feedback']['measured_physical_deg'], [arm, 0, 0, 0, 0, 0, gripper])
                        self.assertEqual(events[-1], ('home_failed', context))
                        self.assertTrue(getattr(robot, '_native_home_inhibited', False))
                        self.assertFalse(report['ok'])
                    self.assertEqual(len(fixture.native_calls), 1)
                    self.assertEqual(report['arm_tolerance_deg'], 5.)
                    self.assertEqual(report['gripper_tolerance_deg'], 3.0)
                    self.assertTrue(any(kind == 'home_progress' for kind, _ in events))

    def test_diagnostic_recorder_failure_does_not_break_homing(self):
        _, robot, monitor = self.fixed_feedback(0, .4)
        def broken(*args, **kwargs):
            raise OSError('disk full')
        report = {}
        self.short_home(robot, monitor, broken, report)
        self.assertTrue(report['ok'])

    def test_progress_visible_with_default_warning_logger(self):
        _, robot, monitor = self.fixed_feedback(0, .4)
        logger = logging.getLogger('native_homing')
        with patch.object(logger, 'level', logging.WARNING):
            with self.assertLogs('native_homing', level=logging.INFO) as logs:
                self.short_home(robot, monitor, lambda *a, **k: None, {})
        self.assertTrue(any('Homing startup/verify_zero' in message for message in logs.output))

    def test_gripper_stall_inhibits_home_and_raises(self):
        from native_homing import HardwareError
        _, robot, monitor = self.fixed_feedback(0, 8.0)
        clock = [0.0]
        def fake_mono():
            return clock[0]
        def fake_sleep(dt):
            clock[0] += max(float(dt), 0.1)
        report = {}
        with patch('native_homing.time.monotonic', side_effect=fake_mono), \
             patch('native_homing.time.sleep', side_effect=fake_sleep), \
             patch('zero_servo.time.monotonic', side_effect=fake_mono):
            with self.assertRaises(HardwareError):
                home_before_policy(robot, monitor, lambda *a, **k: None, report, phase='shutdown')
        self.assertTrue(getattr(robot, '_native_home_inhibited', False))
        self.assertFalse(report['ok'])

    def test_front_home_failure_never_falls_back_to_native_home(self):
        from native_homing import HardwareError
        from front_home import plan_home
        from home_geometry import B601HomeGeometry
        codec = B601HomeGeometry()
        limits = [(-10, 10)] * 6 + [(0, 270)]
        measured = np.array([15.0, 0, 0, 0, 0, 0, 0], dtype=float)
        with self.assertRaises(HardwareError):
            plan_home(codec, measured, limits)


if __name__ == '__main__':
    unittest.main()
