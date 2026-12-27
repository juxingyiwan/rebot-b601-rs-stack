"""No hardware: audit existing-zero motion, aborts and calibration isolation."""
import ast
import logging
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from startup_home import home_before_policy
from shutdown import DRIVER_LOGGER, EpisodeInterrupted
from wire import JOINTS


class StartupHomeTests(unittest.TestCase):
    def make_robot(self,gripper=140.,mode='ok'):
        self.position=np.array([20.,30.,40.,10.,15.,25.,gripper])
        self.commands=[];self.events=[];self.order=[];self.native_calls=[]
        self.config=SimpleNamespace(joint_directions=dict(zip(JOINTS,[1,1,-1,-1,-1,1,6])),
                                    joint_limits={j:(-200,270) for j in JOINTS})
        self.config.joint_limits['gripper']=(0,270)
        def forbidden(*args,**kwargs):raise AssertionError('Calibration/zero writing must never occur')
        def native(**kwargs):
            self.order.append('native');self.native_calls.append(kwargs)
            if mode=='interrupt':raise EpisodeInterrupted(signal.SIGINT)
            if mode=='exception':raise RuntimeError('native failure')
            if mode=='silent_abort':
                logging.getLogger(DRIVER_LOGGER).error('safe_zero aborted');return
            if mode=='skip':return
            self.position[:6]=0
            if abs(self.position[6])>180:self.position[6]=170
            logging.getLogger(DRIVER_LOGGER).info('safe_zero done.')
        def send(command):
            self.order.append('send');self.commands.append(command.copy())
            self.position=np.array([command[j+'.pos']*self.config.joint_directions[j] for j in JOINTS])
            return dict(zip((j+'.pos' for j in JOINTS),self.position.tolist()))
        robot=SimpleNamespace(config=self.config,safe_zero=native,send_action=send,calibrate=forbidden,
                              _save_calibration=forbidden,_emergency_disable_requested=False,
                              motors={j:SimpleNamespace(set_zero_position=forbidden) for j in JOINTS})
        def snapshot():return self.position.copy(),dict(feedback_age_max=.001,temperature_max=30)
        monitor=SimpleNamespace(snapshot=snapshot,refresh_disabled=snapshot)
        return robot,monitor

    def invoke(self,robot,monitor,**kwargs):
        self.report={}
        def event(kind,**data):self.events.append((kind,data))
        with patch('startup_home.time.sleep'):
            return home_before_policy(robot,monitor,event,self.report,**kwargs)

    def test_native_arm_home_then_smooth_gripper_close_without_recalibration(self):
        r,m=self.make_robot();after=self.invoke(r,m)
        self.assertEqual(self.native_calls,[{'exit_on_complete':False}])
        self.assertEqual(self.order[0],'native')
        targets=np.array([c['gripper.pos']*6 for c in self.commands])
        self.assertLessEqual(np.max(abs(np.diff(np.r_[140,targets]))),2.000001)
        self.assertTrue(np.all(np.diff(targets)<=1e-9));self.assertEqual(targets[-1],0)
        np.testing.assert_array_equal(after,np.zeros(7))
        self.assertTrue(self.report['ok']);self.assertFalse(self.report['calibration_written'])
        for c in self.commands:self.assertTrue(all(c[j+'.pos']==0 for j in JOINTS[:6]))

    def test_uses_measured_gripper_after_native_wide_open_recovery(self):
        r,m=self.make_robot(240);self.invoke(r,m)
        self.assertEqual(self.report['after_arm_home_physical'][6],170)
        self.assertAlmostEqual(self.commands[0]['gripper.pos']*6,168)

    def test_negative_feedback_is_not_redefined_or_rejected_by_zero_tolerance(self):
        r,m=self.make_robot(-5.25);self.invoke(r,m)
        self.assertEqual(self.report['after_arm_home_physical'][6],-5.25)
        self.assertTrue(all(c['gripper.pos']==0 for c in self.commands))

    def test_final_feedback_is_recorded_as_measured_not_forced_to_zero(self):
        r,m=self.make_robot(0)
        m.refresh_disabled=lambda:(np.array([.2,.1,-.05,.1,.5,.7,-.2]),{})
        after=self.invoke(r,m)
        self.assertEqual(after[6],-.2);self.assertEqual(self.report['after_physical'][5],.7)

    def test_native_failure_or_skip_never_sends_closure_targets(self):
        for mode in ['silent_abort','skip','exception']:
            with self.subTest(mode=mode):
                r,m=self.make_robot(mode=mode)
                with self.assertRaises(RuntimeError):self.invoke(r,m)
                self.assertFalse(self.commands);self.assertFalse(self.report['ok'])

    def test_ctrl_c_during_native_homing_propagates_without_policy_motion(self):
        r,m=self.make_robot(mode='interrupt')
        with self.assertRaises(EpisodeInterrupted):self.invoke(r,m)
        self.assertFalse(self.commands);self.assertFalse(self.report['ok'])

    def test_feedback_failure_stops_gripper_ramp(self):
        r,m=self.make_robot()
        m.snapshot=lambda:(_ for _ in ()).throw(RuntimeError('stale feedback'))
        with self.assertRaisesRegex(RuntimeError,'stale feedback'):self.invoke(r,m)
        self.assertFalse(self.commands)

    def test_nonfinite_feedback_stops_before_ramp(self):
        r,m=self.make_robot();m.refresh_disabled=lambda:(np.full(7,np.nan),{})
        with self.assertRaisesRegex(RuntimeError,'Invalid feedback'):self.invoke(r,m)
        self.assertFalse(self.commands)

    def test_invalid_speed_is_rejected_before_native_motion(self):
        for speed in [0,-1,float('nan'),float('inf')]:
            r,m=self.make_robot()
            with self.assertRaises(ValueError):self.invoke(r,m,gripper_speed_deg_s=speed)
            self.assertFalse(self.native_calls)

    def test_startup_source_cannot_call_calibration_or_write_zero(self):
        forbidden={'calibrate','set_zero_position','_save_calibration'}
        for name in ['startup_home.py','episode.py']:
            tree=ast.parse((ROOT/'compat/client'/name).read_text())
            calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
            self.assertFalse(calls & forbidden,(name,calls & forbidden))

    def test_installed_native_safe_zero_runs_on_fake_motors_and_gripper_finishes_closed(self):
        from tests.test_shutdown import ShutdownTests
        from unittest.mock import Mock
        robot,positions,calls=ShutdownTests().make_robot()
        old_send=robot.send_action
        def send(command):
            old_send(command)
            return {j+'.pos':positions[j] for j in JOINTS}
        robot.send_action=send
        robot.calibrate=Mock(side_effect=AssertionError('No recalibration'))
        robot._save_calibration=Mock(side_effect=AssertionError('No calibration file writes'))
        for motor in robot.motors.values():
            motor.set_zero_position=Mock(side_effect=AssertionError('No motor zero writes'))
        def snapshot():return np.array([positions[j] for j in JOINTS]),{}
        monitor=SimpleNamespace(snapshot=snapshot,refresh_disabled=snapshot)
        result={}
        with patch('startup_home.time.sleep'),patch('lerobot_robot_seeed_b601.seeed_b601_follower.time.sleep'):
            actual=home_before_policy(robot,monitor,lambda *a,**kw:None,result)
        self.assertTrue(result['ok']);self.assertTrue(robot.is_connected)
        self.assertAlmostEqual(result['after_arm_home_physical'][6],170.)
        np.testing.assert_array_equal(actual,np.zeros(7))
        self.assertFalse(any(kind=='disable' for kind,_ in calls))
        robot.calibrate.assert_not_called();robot._save_calibration.assert_not_called()
        for motor in robot.motors.values():motor.set_zero_position.assert_not_called()


if __name__=='__main__':unittest.main()
