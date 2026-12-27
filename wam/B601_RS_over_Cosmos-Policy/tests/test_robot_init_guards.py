"""Initialization budget/arrival regression tests; fake motor objects only."""
import signal
import time
import unittest
from unittest.mock import patch

import numpy as np
import robot_init as ri
from shutdown import EpisodeInterrupted
from tests import test_robot_init as fixtures


class RobotInitGuardTests(unittest.TestCase):
    def fixture(self, **options):
        f=fixtures.RobotInitTests();f.setUp()
        f.options.update(options);f.plan=ri.sample_plan(f.config,f.options)
        return f

    def run_fake(self,f,*,clock=None,publish=None,check_interrupt=None,sleep=None):
        clock=[0.] if clock is None else clock
        if sleep is None:sleep=lambda dt:clock.__setitem__(0,clock[0]+dt)
        with patch.object(ri.time,'monotonic',side_effect=lambda:clock[0]),patch.object(ri.time,'sleep',side_effect=sleep):
            return ri.move_after_home(f.robot,f.monitor,lambda kind,**data:f.events.append((kind,data)),
                                     f.report,f.plan,publish=publish,check_interrupt=check_interrupt)

    def test_config_bounds_match_deployment_constraints(self):
        for key,value in [('robot_init_speed_deg_s',180.01),('robot_init_accel_deg_s2',360.01),
                          ('robot_init_target_tolerance_deg',10.01),('robot_init_hold_seconds',0),
                          ('robot_init_hold_seconds',30.01),('robot_init_settle_timeout_s',120.01)]:
            with self.subTest(key=key),self.assertRaises(ValueError):ri.validate_options({key:value})
        self.assertEqual(ri.DEFAULTS['robot_init_target_tolerance_deg'],1.5)

    def test_existing_gaussian_target_is_preserved(self):
        f=self.fixture(robot_init_radius_rad=.5)
        np.testing.assert_allclose(f.plan['target_physical_deg'],
            [-1.024401068229262,14.276051061196256,5.144559156947101,
             -9.17733995235708,5.141138998400005,21.87978949467149,0.],atol=1e-12)

    def test_unverified_home_cannot_start_perturbation(self):
        for joint,value in [(0,5.01),(6,3.01)]:
            with self.subTest(joint=joint):
                f=self.fixture();f.position[joint]=value
                with self.assertRaisesRegex(RuntimeError,'calibrated zero'):self.run_fake(f)
                self.assertFalse(f.commands)

    def test_overlong_plan_is_rejected_before_sending(self):
        f=self.fixture(robot_init_speed_deg_s=.001)
        with self.assertRaisesRegex(ValueError,'60 seconds'):self.run_fake(f)
        self.assertFalse(f.commands)

    def test_slow_feedback_command_and_publish_abort(self):
        for stage in ('initial_feedback','snapshot','send','publish'):
            with self.subTest(stage=stage):
                f=self.fixture();clock=[0.]
                def delay(fn):
                    def wrapped(*a,**kw):
                        clock[0]+=.2
                        return fn(*a,**kw)
                    return wrapped
                publish=None
                if stage=='initial_feedback':f.monitor.refresh_disabled=delay(f.monitor.refresh_disabled)
                if stage=='snapshot':f.monitor.snapshot=delay(f.monitor.snapshot)
                if stage=='send':f.robot.send_action=delay(f.robot.send_action)
                if stage=='publish':publish=delay(lambda *a:None)
                self.run_fake(f,clock=clock,publish=publish)
                self.assertTrue(f.report['ok'])
                self.assertIn('robot_init_completed',[kind for kind,_ in f.events])

    def test_late_settle_success_is_rejected_without_a_slow_tick(self):
        f=self.fixture(robot_init_hold_seconds=.09,robot_init_settle_timeout_s=.12)
        with self.assertRaisesRegex(RuntimeError,'did not reach/hold'):self.run_fake(f)
        self.assertFalse(f.report['ok'])

    def test_eleven_second_settle_block_is_rejected(self):
        f=self.fixture();clock=[0.];original=f.robot.send_action;target_hits=[0]
        def send(command):
            q=np.array([command[j+'.pos']*f.config.joint_directions[j] for j in ri.JOINTS])
            if np.allclose(q,f.plan['target_physical_deg'],atol=1e-12,rtol=0):
                target_hits[0]+=1
                if target_hits[0]==3:clock[0]+=11.
            return original(command)
        f.robot.send_action=send
        with self.assertRaisesRegex(RuntimeError,'did not reach/hold target'):self.run_fake(f,clock=clock)
        self.assertFalse(f.report['ok'])

    def test_blocked_driver_is_interrupted_and_alarm_restored(self):
        f=self.fixture();original=ri.bounded_init;before=signal.getsignal(signal.SIGALRM)
        f.robot.send_action=lambda command:time.sleep(1.)
        started=time.monotonic()
        with patch.object(ri,'bounded_init',side_effect=lambda seconds:original(.05)):
            with self.assertRaisesRegex(RuntimeError,'bounded initialization deadline'):
                ri.move_after_home(f.robot,f.monitor,lambda *a,**kw:None,f.report,f.plan)
        self.assertLess(time.monotonic()-started,.5)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL),(0.,0.))
        self.assertEqual(signal.getsignal(signal.SIGALRM),before)
        self.assertFalse(f.report['ok'])

    def test_operator_interrupt_stops_before_next_command(self):
        f=self.fixture();checks=[0]
        def stop():
            checks[0]+=1
            if checks[0]==4:raise EpisodeInterrupted(signal.SIGINT)
        with self.assertRaises(EpisodeInterrupted):self.run_fake(f,check_interrupt=stop)
        self.assertLess(len(f.commands),4)
        self.assertEqual(f.report['status'],'aborted')

    def test_camera_failure_during_motion_is_not_recovered_or_ignored(self):
        f=self.fixture()
        def failed(*a):raise RuntimeError('Camera fault: injected loss')
        with self.assertRaisesRegex(RuntimeError,'Camera fault'):self.run_fake(f,publish=failed)
        self.assertFalse(f.report['ok'])
        self.assertEqual(len(f.commands),1)

    def test_policy_ready_pose_is_measured_and_rechecked(self):
        f=self.fixture();self.run_fake(f)
        state=np.array(f.plan['target_physical_deg']);state[3]+=.7
        actual=ri.confirm_ready_pose(f.plan,state,f.report,lambda *a,**kw:None,{'captured_monotonic':4.})
        np.testing.assert_array_equal(actual,state)
        self.assertTrue(f.report['policy_ready'])
        self.assertEqual(f.report['worst_joint'],'wrist_flex')
        self.assertAlmostEqual(f.report['max_arm_target_error_deg'],.7)
        state[3]+=1.
        with self.assertRaisesRegex(RuntimeError,'pose drifted'):
            ri.confirm_ready_pose(f.plan,state,{},lambda *a,**kw:None,{})
        with self.assertRaisesRegex(RuntimeError,'motor feedback'):
            ri.confirm_ready_pose(f.plan,[float('nan')]*7,{},lambda *a,**kw:None,{})


if __name__=='__main__':unittest.main()
