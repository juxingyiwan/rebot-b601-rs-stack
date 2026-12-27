import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
import unittest
import numpy as np
from async_actions import stitch_continuous_chunk,stitch_async_chunk


class ContinuousActionsTests(unittest.TestCase):
    def setUp(self):
        self.d=np.array([1,1,-1,-1,-1,1,6.])
        physical=np.zeros((16,7));physical[:,1]=np.linspace(8,20,16)
        self.response=dict(actions=physical/self.d,state=[0.]*7,captured_monotonic=10.,generation=1,capture_sequence=0)
        self.trace=[(i,np.array([0,i*.5,0,0,0,0,0.])) for i in range(9)]

    def call(self,**overrides):
        args=dict(result=self.response,now=10.6,observed=self.trace[-1][1],generation=1,directions=self.d,history=self.trace)
        args.update(overrides)
        return stitch_continuous_chunk(**args)

    def test_position_between_origin_and_first_target_does_not_force_reinference(self):
        with self.assertRaises(ValueError):stitch_async_chunk(self.response,10.6,self.trace[-1][1],1,self.d,self.trace)
        actions,info=self.call()
        self.assertEqual(info['skipped_prefix'],0)
        self.assertAlmostEqual(info['matched_progress'],.5)
        np.testing.assert_array_equal(actions,self.response['actions'])

    def test_position_inside_later_segment_preserves_its_next_endpoint(self):
        trace=[(i,np.array([0,i*.5,0,0,0,0,0.])) for i in range(23)]
        actions,info=self.call(history=trace,observed=trace[-1][1])
        self.assertGreater(info['skipped_prefix'],0)
        self.assertGreater(actions[0,1],11.)
        np.testing.assert_array_equal(actions,self.response['actions'][info['skipped_prefix']:])

    def test_geometric_detour_is_not_skipped(self):
        response={**self.response,'actions':self.response['actions'].copy()}
        response['actions'][0,0]=10
        with self.assertRaises(ValueError):self.call(result=response)

    def test_unexecuted_gripper_open_close_is_not_skipped(self):
        response={**self.response,'actions':self.response['actions'].copy()}
        response['actions'][0,6]=20
        with self.assertRaises(ValueError):self.call(result=response)

    def test_feedback_detour_outside_corridor_is_rejected(self):
        trace=[(i,q.copy()) for i,q in self.trace];trace[4][1][0]=5
        with self.assertRaises(ValueError):self.call(history=trace)

    def test_executed_plateau_is_exhausted(self):
        response={**self.response,'actions':np.tile([0,4,0,0,0,0,0.],(16,1))}
        with self.assertRaisesRegex(ValueError,'already consumed'):self.call(result=response)

    def test_old_generation_and_expired_frame_are_rejected(self):
        for fields in (dict(generation=2),dict(now=12),dict(now=9)):
            with self.subTest(fields=fields),self.assertRaises(ValueError):self.call(**fields)

    def test_stationary_scene_keeps_model_actions(self):
        actions,info=self.call(observed=np.zeros(7),history=[(0,np.zeros(7))])
        np.testing.assert_array_equal(actions,self.response['actions'])
        self.assertEqual(info['alignment'],'origin_still_matches')

    def test_round_trip_to_origin_needs_new_observation(self):
        with self.assertRaisesRegex(ValueError,'returned to the old pose'):
            self.call(observed=np.zeros(7),history=self.trace+[(9,np.zeros(7))])

    def test_motor_signs_and_gripper_scale(self):
        response={**self.response,'actions':self.response['actions'].copy()}
        response['actions'][:,2]=-response['actions'][:,1]
        response['actions'][:,6]=response['actions'][:,1]/2
        trace=[(i,np.array([0,i*.5,i*.5,0,0,0,i*1.5])) for i in range(9)]
        actions,info=self.call(result=response,observed=trace[-1][1],history=trace)
        np.testing.assert_array_equal(actions,response['actions'])

    def test_bounded_corridor_keeps_absolute_model_targets(self):
        trace=[(i,q.copy()) for i,q in self.trace]
        for i,q in trace:q[0]=min(i*.5,2.)
        with self.assertRaises(ValueError):self.call(history=trace,observed=trace[-1][1])
        actions,info=self.call(history=trace,observed=trace[-1][1],corridor_arm_degrees=3.)
        np.testing.assert_array_equal(actions,self.response['actions'])
        self.assertEqual(info['corridor_arm_degrees'],3.)

    def test_corridor_cannot_exceed_existing_target_lead_bound(self):
        for value in (0,6,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):self.call(corridor_arm_degrees=value)


if __name__=='__main__':unittest.main()
