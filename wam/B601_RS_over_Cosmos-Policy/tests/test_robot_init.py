import ast,json,signal,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from robot_init import DEFAULTS,sample_plan,move_after_home,validate_options
from wire import JOINTS
from shutdown import EpisodeInterrupted
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig

class RobotInitTests(unittest.TestCase):
 def setUp(self):
  self.config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE',cameras={})
  self.options=dict(DEFAULTS,robot_init=True,robot_init_radius_rad=.1);self.plan=sample_plan(self.config,self.options)
  self.position=np.zeros(7);self.commands=[];self.events=[];self.report={}
  def forbidden(*a,**kw):raise AssertionError('Must never calibrate/write zero')
  def send(command):
   self.position=np.array([command[j+'.pos']*self.config.joint_directions[j] for j in JOINTS])
   self.commands.append(self.position.copy());return {j+'.pos':float(x) for j,x in zip(JOINTS,self.position)}
  self.robot=SimpleNamespace(config=self.config,send_action=send,calibrate=forbidden,_save_calibration=forbidden,
      motors={j:SimpleNamespace(set_zero_position=forbidden) for j in JOINTS},_emergency_disable_requested=False)
  self.monitor=SimpleNamespace(refresh_disabled=lambda:(self.position.copy(),{}),snapshot=lambda:(self.position.copy(),{}))
 def invoke(self):
  clock=[0.]
  def sleep(dt):clock[0]+=dt
  with patch('robot_init.time.sleep',side_effect=sleep),patch('robot_init.time.monotonic',side_effect=lambda:clock[0]):
   return move_after_home(self.robot,self.monitor,lambda kind,**data:self.events.append((kind,data)),self.report,self.plan)
 def test_reproducible_joint_radius_native_limits_and_closed_gripper(self):
  self.assertEqual(self.plan,sample_plan(self.config,self.options))
  q=np.array(self.plan['target_physical_deg']);limits=np.array(self.plan['native_limits_deg'])
  self.assertAlmostEqual(np.linalg.norm(np.deg2rad(q[:6])),.1,places=12);self.assertEqual(q[6],0)
  self.assertTrue(np.all(q>=limits[:,0]) and np.all(q<=limits[:,1]));self.assertGreater(self.plan['rejected_samples'],0)
  other=sample_plan(self.config,dict(self.options,robot_init_variant=2));self.assertNotEqual(other['target_physical_deg'],q.tolist())
 def test_radius_alone_controls_both_entry_modes(self):
  self.assertFalse(validate_options({})['robot_init'])
  self.assertFalse(validate_options(dict(robot_init=True,robot_init_radius_rad=0))['robot_init'])
  self.assertTrue(validate_options(dict(robot_init=False,robot_init_radius_rad=.5))['robot_init'])
  for radius in (-.1,float('inf'),float('nan'),2.01):
   with self.assertRaises(ValueError):validate_options(dict(robot_init_radius_rad=radius))
 def test_sampling_does_not_change_policy_rng(self):
  np.random.seed(9);before=np.random.get_state();sample_plan(self.config,self.options);after=np.random.get_state()
  np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])
 def test_native_direction_conversion_smooth_limits_and_arrival(self):
  actual=self.invoke();np.testing.assert_allclose(actual,self.plan['target_physical_deg'],atol=1e-12)
  q=np.vstack([np.zeros(7),self.commands]);velocity=np.diff(q,axis=0)*30
  self.assertLessEqual(abs(velocity).max(),5+1e-6);self.assertLessEqual(abs(np.diff(velocity,axis=0)*30).max(),20+1e-6)
  self.assertTrue(np.all(q[:,6]==0));self.assertTrue(self.report['ok']);self.assertFalse(self.report['calibration_written'])
 def test_unreached_target_prevents_recording_and_policy(self):
  self.monitor.refresh_disabled=lambda:(np.zeros(7),{})
  with self.assertRaisesRegex(RuntimeError,'did not reach/hold target'):self.invoke()
  self.assertFalse(self.report['ok'])
  self.assertGreater(max(self.report['arm_target_error_deg']),4.)
  self.assertFalse(any(kind=='robot_init_completed' for kind,_ in self.events))
 def test_hold_restarts_after_feedback_leaves_tolerance(self):
  counter=[0];target=np.array(self.plan['target_physical_deg'])
  def read():
   counter[0]+=1
   if counter[0]==1:return np.zeros(7),{}
   state=target.copy()
   if counter[0]==10:state[0]+=2.
   return state,{}
  self.monitor.refresh_disabled=read
  self.invoke()
  self.assertTrue(self.report['arrival_check_enabled'])
  self.assertGreaterEqual(counter[0],25)
 def test_invalid_feedback_still_stops(self):
  self.monitor.refresh_disabled=lambda:(np.full(7,np.nan),{})
  with self.assertRaisesRegex(RuntimeError,'Invalid Robot Init motor feedback'):self.invoke()
 def test_arrival_parameters_are_validated_and_retained(self):
  import argparse
  from robot_init import add_arguments
  parser=argparse.ArgumentParser();add_arguments(parser)
  args=parser.parse_args(['--robot-init-radius-rad=.1','--robot-init-target-tolerance-deg=.8','--robot-init-settle-timeout-s=12'])
  options=validate_options(vars(args))
  self.assertEqual(options['robot_init_target_tolerance_deg'],.8)
  self.assertEqual(options['robot_init_settle_timeout_s'],12)
  for key in ('robot_init_target_tolerance_deg','robot_init_settle_timeout_s'):
   with self.assertRaises(ValueError):validate_options(dict(self.options,**{key:0}))
 def test_native_guard_and_changed_target_are_rejected(self):
  self.robot._emergency_disable_requested=True
  with self.assertRaisesRegex(RuntimeError,'guard'):self.invoke()
  self.assertEqual(len(self.commands),0)
  self.robot._emergency_disable_requested=False
  self.robot.send_action=lambda command:{j+'.pos':0. for j in JOINTS}
  with self.assertRaisesRegex(RuntimeError,'altered'):self.invoke()
 def test_interrupt_propagates_to_episode_shutdown(self):
  self.monitor.snapshot=lambda:(_ for _ in ()).throw(EpisodeInterrupted(signal.SIGINT))
  with self.assertRaises(EpisodeInterrupted):self.invoke()
  self.assertFalse(self.report['ok'])
 def test_invalid_options_fail_before_commands(self):
  for changes in ({'startup_home':False},{'robot_init_radius_rad':float('nan')},{'robot_init_radius_rad':2.1},
                  {'robot_init_variant':0},{'robot_init_seed':-1},{'robot_init_speed_deg_s':0}):
   with self.assertRaises(ValueError):validate_options(dict(self.options,**changes))
  self.assertEqual(self.commands,[])
 def test_no_calibration_or_motor_zero_calls(self):
  tree=ast.parse((Path(__file__).resolve().parents[1]/'compat/client/robot_init.py').read_text())
  calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
  self.assertFalse(calls & {'calibrate','set_zero_position','_save_calibration'})

if __name__=='__main__':unittest.main()
