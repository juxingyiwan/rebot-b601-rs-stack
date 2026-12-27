"""Run the installed driver's reset/disconnect against fake motors only."""
import contextlib
import io
import logging
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shutdown import DRIVER_LOGGER, disconnect_with_reset
from wire import JOINTS


class ShutdownTests(unittest.TestCase):
    def make_robot(self):
        from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig
        robot=object.__new__(SeeedB601RSFollower)
        robot.id='FAKE_NO_HARDWARE'
        robot.config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE')
        robot.bus=Mock();robot.cameras={};robot.motor_names=list(JOINTS)
        robot._in_safe_zero=False;robot._emergency_disable_requested=False
        robot._skip_safe_zero_on_disconnect=False
        positions=dict(zip(JOINTS,[4.,6.,8.,-4.,3.,2.,200.]))
        calls=[]
        class Motor:
            def __init__(self,name):self.name=name
            def request_feedback(self):pass
            def get_state(self):return SimpleNamespace(pos=math.radians(positions[self.name]))
            def disable(self):calls.append(('disable',self.name))
            def clear_error(self):pass
            def close(self):calls.append(('close',self.name))
        robot.motors={name:Motor(name) for name in JOINTS}
        robot._read_motor_temperatures=lambda:{name:30. for name in JOINTS}
        def send(action):
            self.assertFalse(any(kind=='disable' for kind,_ in calls),'Disabled before reset completed')
            for name in JOINTS:
                if name+'.pos' in action:
                    positions[name]=action[name+'.pos']*robot.config.joint_directions[name]
            calls.append(('action',dict(positions)))
            return {j+'.pos':positions[j] for j in JOINTS}
        robot.send_action=send
        import numpy as np
        def snapshot(): return np.array([positions[j] for j in JOINTS]), {}
        robot._feedback_monitor=SimpleNamespace(snapshot=snapshot,refresh_disabled=snapshot)
        return robot,positions,calls

    def run_reset(self,robot):
        with contextlib.redirect_stdout(io.StringIO()), patch(
                'lerobot_robot_seeed_b601.seeed_b601_follower.time.sleep'):
            return disconnect_with_reset(robot,lambda *a,**kw:None)

    def test_native_stages_run_before_disable_and_bus_close(self):
        robot,positions,calls=self.make_robot();bus=robot.bus
        result=self.run_reset(robot)
        self.assertTrue(result['ok'],result)
        self.assertFalse(robot.is_connected)
        self.assertEqual([positions[name] for name in JOINTS[:6]],[0.]*6)
        self.assertAlmostEqual(positions['gripper'],0.)
        self.assertTrue(result['zero_verified'])
        first=next(value for kind,value in calls if kind=='action')
        self.assertAlmostEqual(first['shoulder_lift'],6.)
        self.assertAlmostEqual(first['elbow_flex'],8.)
        self.assertLess(abs(first['shoulder_pan']),4.)
        self.assertEqual(sum(kind=='disable' for kind,_ in calls),7)
        bus.close.assert_called_once()

    def test_swallowed_driver_reset_exception_is_reported(self):
        robot,_,_=self.make_robot()
        robot.safe_zero=Mock(side_effect=RuntimeError('INJECTED feedback unavailable'))
        result=self.run_reset(robot)
        self.assertFalse(result['ok'])
        self.assertFalse(result['driver_completed'])
        self.assertTrue(result['disconnected'])
        self.assertTrue(any('INJECTED feedback unavailable' in error for error in result['errors']))
        robot.safe_zero.assert_called_once_with(exit_on_complete=False)

    def test_emergency_skip_is_not_reported_as_completed(self):
        robot,_,calls=self.make_robot();robot._emergency_disable_requested=True
        result=self.run_reset(robot)
        self.assertFalse(result['ok'])
        self.assertFalse(any(kind=='action' for kind,_ in calls))

    def test_disconnect_exception_restores_logger(self):
        robot=SimpleNamespace(disconnect=Mock(side_effect=OSError('CAN disconnected')),is_connected=True)
        logger=logging.getLogger(DRIVER_LOGGER);level=logger.level;handlers=list(logger.handlers)
        result=self.run_reset(robot)
        self.assertFalse(result['ok']);self.assertIn('OSError: CAN disconnected',result['errors'])
        self.assertEqual(logger.level,level);self.assertEqual(logger.handlers,handlers)

    def test_closed_terminal_does_not_interrupt_native_reset(self):
        robot,_,_=self.make_robot()
        closed=io.StringIO();closed.close()
        with contextlib.redirect_stdout(closed),patch(
                'lerobot_robot_seeed_b601.seeed_b601_follower.time.sleep'):
            result=disconnect_with_reset(robot,lambda *a,**kw:None)
        self.assertTrue(result['ok'],result)

    def test_native_failure_is_latched_and_never_retried_by_disconnect(self):
        robot,_,calls=self.make_robot()
        robot.safe_zero=Mock(side_effect=RuntimeError('native arrival failure'))
        bus=robot.bus
        result=self.run_reset(robot)
        self.assertFalse(result['ok'])
        self.assertFalse(result['zero_verified'])
        self.assertTrue(result['disconnected'])
        self.assertFalse(getattr(robot, '_native_home_inhibited', False))
        robot.safe_zero.assert_called_once_with(exit_on_complete=False)
        self.assertEqual(sum(k=='disable' for k,_ in calls),7)
        bus.close.assert_called_once()

    def test_existing_home_failure_skips_motion_but_still_cleans_up(self):
        robot,_,calls=self.make_robot()
        robot.safe_zero=Mock(wraps=robot.safe_zero)
        robot._native_home_inhibited='prior startup home failed'
        result=self.run_reset(robot)
        self.assertTrue(result['ok'])
        self.assertTrue(result['disconnected'])
        robot.safe_zero.assert_called_once_with(exit_on_complete=False)
        self.assertEqual(sum(k=='disable' for k,_ in calls),7)
        robot2,_,calls2=self.make_robot()
        robot2._emergency_disable_requested=True
        robot2.safe_zero=Mock(side_effect=AssertionError('Must not retry'))
        result2=self.run_reset(robot2)
        self.assertFalse(result2['ok'])
        self.assertTrue(result2['disconnected'])
        robot2.safe_zero.assert_not_called()
        self.assertEqual(sum(k=='disable' for k,_ in calls2),7)


if __name__=='__main__':unittest.main()
