"""Native trajectory and failure handling with fake motors; never open CAN."""
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock
import numpy as np
from tests import test_shutdown
from startup_home import home_before_policy
from shutdown import disconnect_with_reset, DRIVER_LOGGER
from native_homing import NativeHome, HomingTimeout, homing_deadline
from wire import JOINTS

class NativeHomingTests(unittest.TestCase):
    def test_emergency_flag_prevents_native_motion(self):
        robot,positions,calls=test_shutdown.ShutdownTests().make_robot()
        robot._emergency_disable_requested=True
        robot.safe_zero=Mock(side_effect=AssertionError('Must not home'))
        with self.assertRaisesRegex(RuntimeError,'emergency disable'):
            home_before_policy(robot,robot._feedback_monitor,lambda *a,**kw:None,{})
        robot.safe_zero.assert_not_called()
        robot.bus=None

    def test_swallowed_disconnect_error_is_not_reported_as_success(self):
        robot,positions,calls=test_shutdown.ShutdownTests().make_robot()
        original=robot.disconnect
        def disconnect():
            original()
            logging.getLogger(DRIVER_LOGGER).error('INJECTED disable error')
        robot.disconnect=disconnect
        with patch('time.sleep'):
            result=disconnect_with_reset(robot,lambda *a,**kw:None)
        self.assertFalse(result['ok'])
        self.assertIn('INJECTED disable error',result['errors'])

    def test_missing_workspace_does_not_change_native_home(self):
        robot,positions,calls=test_shutdown.ShutdownTests().make_robot()
        with patch.dict('os.environ',{'B601_WORKSPACE_CONFIG':'/nonexistent/workspace.json'}), patch('time.sleep'):
            result=disconnect_with_reset(robot,lambda *a,**kw:None)
        self.assertTrue(result['ok'],result)
        self.assertEqual(list(positions.values()),[0.]*7)

    def test_logged_completion_without_measured_arm_arrival_fails_and_cleans_up(self):
        robot,positions,calls=test_shutdown.ShutdownTests().make_robot()
        robot.safe_zero=Mock(side_effect=lambda **kw:logging.getLogger(DRIVER_LOGGER).info('safe_zero done.'))
        with patch('native_homing.homing_deadline',lambda seconds:homing_deadline(.03)):
            result=disconnect_with_reset(robot,lambda *a,**kw:None)
        self.assertTrue(result['driver_completed'])
        self.assertFalse(result['zero_verified'])
        self.assertFalse(result['ok'])
        self.assertTrue(result['disconnected'])
        self.assertTrue(any('HomingTimeout' in s for s in result['errors']))
        robot.safe_zero.assert_called_once()
        self.assertEqual(sum(k=='disable' for k,_ in calls),7)

    def test_gripper_must_arrive_before_zero_is_verified(self):
        robot,positions,calls=test_shutdown.ShutdownTests().make_robot()
        original=robot.send_action
        def stuck(command):
            sent=original(command)
            positions['gripper']=170.
            return sent
        robot.send_action=stuck
        original_init=NativeHome.__init__
        def initialize(self,*args,**kwargs):
            original_init(self,*args,**kwargs)
            self.shutdown_cfg.home_timeout_s=.4
        with patch.object(NativeHome,'__init__',initialize),patch('time.sleep'):
            result=disconnect_with_reset(robot,lambda *a,**kw:None)
        self.assertTrue(result['driver_completed'])
        self.assertFalse(result['ok'])
        self.assertFalse(result['zero_verified'])
        self.assertEqual(sum(k=='disable' for k,_ in calls),7)

    def test_every_native_frame_requires_fresh_feedback(self):
        from feedback import MotorTemperatureGuard
        class Driver:
            def send_action(self, action): return action
        class Guarded(MotorTemperatureGuard,Driver): pass
        robot=Guarded();robot._b601_home_active=True
        robot._feedback_monitor=SimpleNamespace(error=None,refresh_disabled=Mock(side_effect=RuntimeError('stale feedback')))
        with self.assertRaisesRegex(RuntimeError,'stale feedback'):
            robot.send_action({'shoulder_pan.pos':0.})
        robot._feedback_monitor.refresh_disabled.assert_called_once()

if __name__=='__main__':unittest.main()
