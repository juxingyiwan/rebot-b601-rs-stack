import signal,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tools import initialize_robot as tool
from robot_init import DEFAULTS
from wire import JOINTS
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig

class ToolTests(unittest.TestCase):
 def run_case(self,radius,interrupt=False,fault=False):
  cfg=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE',cameras={})
  calls=[];zero=np.zeros(7);actual=np.array([1,2,3,4,5,6,0.],dtype=float)
  motors={j:SimpleNamespace(robstride_get_param_i8=lambda *a:0,disable=lambda:calls.append('disable')) for j in JOINTS}
  robot=SimpleNamespace(config=cfg,motors=motors,is_connected=True,send_action=lambda d:d,_emergency_disable_requested=False)
  hardware=SimpleNamespace(config=cfg,robot=robot,close=lambda:calls.append('close'))
  ticks=[0]
  def snapshot():
   ticks[0]+=1
   if fault=='thermal_interrupt':
    robot._motor_fault_reason='shoulder_lift: motor temperature 6537.6°C'
    raise tool.EpisodeInterrupted(signal.SIGINT)
   if interrupt:raise tool.EpisodeInterrupted(signal.SIGINT)
   if fault:raise RuntimeError('CAN unavailable')
   if ticks[0]>=4:raise tool.EpisodeInterrupted(signal.SIGINT)
   return actual.copy(),{}
  monitor=SimpleNamespace(refresh_disabled=lambda:(zero.copy(),{}),snapshot=snapshot,close=lambda:calls.append('monitor_close'))
  def home(*a,**kw):calls.append('home');return zero.copy()
  def move(*a,**kw):calls.append('perturb');return actual.copy()
  def forbidden_disconnect(*a,**kw):raise AssertionError('Tool exit must not invoke native disconnect/homing')
  robot.disconnect=forbidden_disconnect
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp)
   with patch.object(tool,'ROOT',root),patch.object(tool,'FeedbackMonitor',return_value=monitor),patch.object(tool,'enable_motor_with_diagnostics'),patch.object(tool,'home_before_policy',side_effect=home),patch.object(tool,'move_after_home',side_effect=move):
    report=tool.execute(dict(DEFAULTS,robot_init_radius_rad=radius),root/'output',hardware_factory=lambda:hardware)
  self.assertEqual(calls[-2:],['monitor_close','close'])
  self.assertEqual(calls.count('home'),1)
  self.assertEqual(calls.count('disable'),7 if fault else 0)
  self.assertFalse(report['auto_reset']['requested'])
  self.assertEqual(report['exit_motor_handling']['preserve_enable_requested'],not fault)
  if not interrupt and not fault:self.assertEqual(ticks[0],4)
  self.assertEqual(report['policy_queries'],0);self.assertFalse(report['calibration_written'])
  self.assertEqual(calls[:2],['home','perturb'] if radius else ['home','monitor_close'])
  np.testing.assert_array_equal(report['initial_physical'],actual if radius else zero)
  return report
 def test_perturbed_command_and_cleanup(self):self.assertEqual(self.run_case(.5)['outcome'],'interrupted')
 def test_zero_skips_perturbation(self):self.assertEqual(self.run_case(0)['outcome'],'interrupted')
 def test_ctrl_c_preserves_enable_without_exit_home(self):self.assertEqual(self.run_case(.5,interrupt=True)['outcome'],'interrupted')
 def test_native_feedback_fault_disables_without_exit_home(self):
  r=self.run_case(.5,fault=True);self.assertEqual(r['outcome'],'fault');self.assertIn('CAN unavailable',r['errors'][0])
 def test_ctrl_c_cannot_preserve_enable_after_thermal_fault(self):
  r=self.run_case(.5,fault='thermal_interrupt');self.assertEqual(r['outcome'],'fault')
  self.assertIn('6537.6',r['errors'][0])

if __name__=='__main__':unittest.main()
