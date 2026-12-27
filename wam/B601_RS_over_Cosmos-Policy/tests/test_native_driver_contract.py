"""Compare native collection calls with adapted calls using the real driver code.

No Robot/Controller/CAN/camera is instantiated: the actual send_action methods
run on fake motors, and SDK calls are captured as tuples instead of transmitted.
"""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import math
import types
import unittest
import numpy as np
from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
from lerobot_robot_seeed_b601.seeed_b601_follower import SeeedB601FollowerBase
from lerobot_robot_seeed_b601.seeed_b601_rs_follower import SeeedB601RSFollower
from episode_guard import EpisodeGuard
from wire import JOINTS


class FakeDriver:
    def __init__(self):
        self.config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE')
        self.is_connected=True;self._in_safe_zero=False;self.motor_type='rs'
        self.motor_names=list(JOINTS);self.calls=[]
        self.bus=types.SimpleNamespace(poll_feedback_once=lambda:None)
        self.motors={}
        for name in JOINTS:
            state=types.SimpleNamespace(pos=0.,vel=0.)
            self.motors[name]=types.SimpleNamespace(
                state=state,get_state=lambda s=state:s,request_feedback=lambda:None,
                send_mit=lambda *args,n=name:self.calls.append((n,*args)))
        self.mit_output_torque_limit=types.MethodType(SeeedB601RSFollower.mit_output_torque_limit,self)
    def _check_motor_temperatures(self,*args,**kwargs):pass
    def send(self,commands):
        self.calls=[]
        return SeeedB601FollowerBase.send_action(self,commands)
    def observe(self,values):
        for name,degree in zip(JOINTS,values):self.motors[name].state.pos=math.radians(float(degree))


class NativeDriverContractTests(unittest.TestCase):
    def check_sequence(self,actions,states):
        direct=FakeDriver();adapted=FakeDriver()
        guard=EpisodeGuard(adapted.config,states[0])
        for raw,observed in zip(actions,states):
            direct.observe(observed);adapted.observe(observed)
            expected=direct.send(dict(zip((n+'.pos' for n in JOINTS),raw.tolist())))
            commands,record=guard.apply(raw,observed,1/30)
            actual=adapted.send(commands)
            np.testing.assert_array_equal(list(commands.values()),raw)
            self.assertEqual(expected,actual)
            self.assertEqual(direct.calls,adapted.calls)
            np.testing.assert_allclose(list(actual.values()),record['sent_physical'],atol=1e-5,rtol=0)
            for name,p_des,*rest in adapted.calls[:6]:
                self.assertAlmostEqual(p_des,math.radians(actual[name+'.pos']),places=12)
        self.assertEqual(len(adapted.calls),7)

    def test_symbols_native_bounds_and_gripper_torque_match_collection(self):
        actions=np.array([[.2,42.1,-36.5,21.4,-12.1,17.7,21.5],
                          [30,100,-100,100,100,100,100],
                          [-160,-1,-220,95,-100,150,-1],
                          [0,0,0,0,0,0,0]],dtype=float)
        states=np.array([[0]*7,[.4,10.3,7,-9.6,7.4,9.6,50.1],
                         [20,70,60,-30,10,20,80],[15,30,20,-10,0,5,30]],dtype=float)
        self.check_sequence(actions,states)

    def test_recorded_training_and_failed_rollout_actions(self):
        fixture=ROOT/'tests/fixtures/native_execution_actions.npz'
        if not fixture.exists():self.skipTest('Recorded fixture not installed')
        with np.load(fixture,allow_pickle=False) as f:
            self.check_sequence(f['actions'],f['states'])

    def test_relative_target_override_cannot_silently_change_audited_contract(self):
        config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE')
        config.max_relative_target=5.
        with self.assertRaisesRegex(ValueError,'max_relative_target'):
            EpisodeGuard(config,np.zeros(7))


if __name__=='__main__':unittest.main()
