import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
"""Hardware-free native command preservation and response validation."""
import unittest
import numpy as np
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
from episode_guard import EpisodeGuard,accept_chunk


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.config=SeeedB601RSFollowerConfig(port='can0')

    def test_gripper_is_enabled_once_in_physical_coordinates(self):
        guard=EpisodeGuard(self.config,np.zeros(7))
        commands,record=guard.apply([0,0,0,0,0,0,45],np.zeros(7),1/30)
        self.assertEqual(commands['gripper.pos'],45)
        self.assertEqual(record['sent_physical'][6],270)

    def test_original_commands_reach_driver_with_native_limit_prediction(self):
        guard=EpisodeGuard(self.config,np.zeros(7));observed=np.zeros(7)
        raw=[30,100,-100,100,100,100,100]
        commands,record=guard.apply(raw,observed,1/30)
        np.testing.assert_array_equal(list(commands.values()),raw)
        np.testing.assert_array_equal(record['sent_physical'],[30,100,100,-80,-90,100,270])
        self.assertEqual(record['clipping_source'],'driver_joint_limits')

    def test_gripper_object_contact_does_not_trigger_arm_tracking_fault(self):
        guard=EpisodeGuard(self.config,[0,0,0,0,0,0,120])
        for _ in range(25):guard.apply([0]*7,[0,0,0,0,0,0,120],1/30)

    def test_normal_tracking_lag_does_not_rewrite_or_reject_commands(self):
        guard=EpisodeGuard(self.config,np.zeros(7))
        raw=[0,42,-36,0,0,0,0]
        commands,record=guard.apply(raw,[0,10,7,0,0,0,0],1/30)
        np.testing.assert_array_equal(list(commands.values()),raw)
        np.testing.assert_array_equal(record['sent_physical'],[0,42,36,0,0,0,0])

    def test_measured_gripper_offset_does_not_reject_start_or_feedback(self):
        for degree in (-2.3731327056884766,-6.613984,273.):
            with self.subTest(degree=degree):
                position=np.array([0,0,0,0,0,0,degree])
                guard=EpisodeGuard(self.config,position)
                for _ in range(3):
                    _,record=guard.apply([0]*7,position,1/30)
                    self.assertGreaterEqual(record['sent_physical'][6],guard.limits[6,0])
                    self.assertLessEqual(record['sent_physical'][6],guard.limits[6,1])
                self.assertEqual(position[6],degree)

    def test_nan_and_late_tick(self):
        for raw,dt in [([float('nan')]*7,1/30),([0]*7,0.),([0]*7,-.1)]:
            with self.assertRaises(ValueError):EpisodeGuard(self.config,np.zeros(7)).apply(raw,np.zeros(7),dt)
        cmds,_=EpisodeGuard(self.config,np.zeros(7)).apply([0]*7,np.zeros(7),.2)
        self.assertEqual(len(cmds),7)

    def test_old_generation_or_late_actions_never_resume(self):
        response={'generation':1,'captured_monotonic':10.,'state':[0]*7,'actions':np.zeros((16,7))}
        for now,generation in [(10.5,2),(40.001,1),(9,1)]:
            with self.assertRaises(ValueError):accept_chunk(response,now,np.zeros(7),generation)

    def test_robot_drift_allows_pending_action(self):
        response={'generation':1,'captured_monotonic':10.,'state':[0]*7,'actions':np.zeros((16,7))}
        self.assertEqual(accept_chunk(response,10.5,[0,2.01,0,0,0,0,0],1).shape,(16,7))
        self.assertEqual(accept_chunk(response,10.5,np.zeros(7),1).shape,(16,7))


if __name__=='__main__':unittest.main()
