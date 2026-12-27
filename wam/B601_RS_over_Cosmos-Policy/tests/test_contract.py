import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
"""Hardware-free checks of transport identity and short-motion bounds."""
import unittest
import numpy as np
from wire import encode_request, decode_request, validate_response, SCHEMA
from tools.diagnostics.safety import ActionGuard
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig


class ContractTests(unittest.TestCase):
    def test_rgb_and_physical_state_round_trip(self):
        image = np.zeros((480,640,3),dtype=np.uint8)
        image[:,:,0] = np.arange(640,dtype=np.uint16).astype(np.uint8)
        image[:,:,2] = 237
        obs = dict(primary_image=image,wrist_image=image[:,:,::-1].copy(),proprio=np.arange(7,dtype=np.float32))
        restored = decode_request(encode_request(obs,'test',1.0))
        for key in obs:
            np.testing.assert_array_equal(obs[key],restored[key])

    def test_missing_state_not_substituted_with_zero(self):
        obs = dict(primary_image=np.zeros((224,224,3),np.uint8),wrist_image=np.zeros((224,224,3),np.uint8),proprio=[0]*6+[float('nan')])
        with self.assertRaises(ValueError): decode_request(encode_request(obs,'test',1.0))

    def test_wrong_model_and_stale_id_rejected(self):
        response=dict(schema=SCHEMA,request_id='wanted',model_sha256='abc',actions=np.zeros((16,7)).tolist())
        for key,value in [('request_id','old'),('model_sha256','different'),('actions',[[0]*7])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_response({**response,key:value},'wanted','abc')

    def test_sign_scale_limits_and_gripper_hold(self):
        config=SeeedB601RSFollowerConfig(port='can0')
        initial=np.array([0,1,1,0,0,0,12.])
        guard=ActionGuard(config,initial)
        previous=initial.copy()
        for _ in range(150):
            commands,record=guard.apply([100,100,-100,-100,-100,100,100],previous,1/30)
            physical=np.array(list(commands.values()))*guard.directions
            self.assertLessEqual(float(np.max(np.abs(physical-previous))),2/30+1e-9)
            self.assertLessEqual(float(np.max(np.abs(physical[:6]-initial[:6]))),3.000001)
            self.assertEqual(physical[6],initial[6])
            self.assertGreaterEqual(physical[2],previous[2])
            previous=physical

    def test_tracking_error_late_tick_and_bad_actions_rejected(self):
        config=SeeedB601RSFollowerConfig(port='can0')
        for action,observed,dt in [([0]*7,[10]*7,1/30),([0]*7,[0]*7,0.0),([float('nan')]*7,[0]*7,1/30)]:
            with self.assertRaises(ValueError):
                ActionGuard(config,np.zeros(7)).apply(action,observed,dt)
        _, clamped = ActionGuard(config, np.zeros(7)).apply([100]*7, [0]*7, 0.2)
        self.assertLessEqual(float(np.max(np.abs(clamped['limited_physical']))), 2.0 * 0.15 + 1e-9)

    def test_short_test_accepts_measured_gripper_offset(self):
        config=SeeedB601RSFollowerConfig(port='can0')
        observed=np.array([0,0,0,0,0,0,-2.3731327056884766])
        guard=ActionGuard(config,observed)
        _,record=guard.apply([0]*7,observed,1/30)
        self.assertEqual(record['limited_physical'][6],config.joint_limits['gripper'][0])


if __name__=='__main__':unittest.main()
