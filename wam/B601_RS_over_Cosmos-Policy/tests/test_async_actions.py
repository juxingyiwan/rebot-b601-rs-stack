import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
"""Pure alignment checks; no CAN, camera or network connection is opened."""
import unittest
import numpy as np
from async_actions import stitch_async_chunk


class AsyncActionsTests(unittest.TestCase):
    def setUp(self):
        self.directions=np.array([1,1,-1,-1,-1,1,6.])
        self.physical=np.zeros((16,7));self.physical[:,1]=np.arange(1,17)*.5
        self.result=dict(actions=self.physical/self.directions,state=[0.]*7,
                         generation=2,captured_monotonic=10.,capture_sequence=0)
        self.observed=np.zeros(7);self.observed[1]=4
        self.history=[(i,np.array([0,i*.5,0,0,0,0,0.])) for i in range(9)]

    def stitch(self,**kwargs):
        args=dict(result=self.result,now=10.8,observed=self.observed,generation=2,
                  directions=self.directions,history=self.history)
        args.update(kwargs)
        return stitch_async_chunk(**args)

    def test_measured_prefix_is_skipped_without_modifying_remaining_actions(self):
        actions,info=self.stitch()
        self.assertEqual(info['skipped_prefix'],8)
        np.testing.assert_array_equal(actions,self.result['actions'][8:])
        self.assertGreater(actions[0,1],self.observed[1])

    def test_stationary_snapshot_keeps_the_entire_chunk(self):
        actions,info=self.stitch(observed=np.zeros(7),history=[(0,np.zeros(7))])
        self.assertEqual(actions.shape,(16,7));self.assertEqual(info['skipped_prefix'],0)

    def test_returning_to_origin_does_not_replay_an_already_traversed_loop(self):
        with self.assertRaisesRegex(ValueError,'returned to the old pose'):
            self.stitch(observed=np.zeros(7),history=self.history+[(9,np.zeros(7))])

    def test_fully_consumed_path_requests_new_observation(self):
        observed=np.zeros(7);observed[1]=8
        history=[(i,np.array([0,i*.5,0,0,0,0,0.])) for i in range(17)]
        with self.assertRaisesRegex(ValueError,'already consumed'):
            self.stitch(observed=observed,history=history)

    def test_matching_endpoint_does_not_skip_unobserved_detour(self):
        result={**self.result,'actions':self.result['actions'].copy()}
        result['actions'][0,0]=10
        with self.assertRaisesRegex(ValueError,'not traversed'):self.stitch(result=result)

    def test_gripper_open_close_cannot_be_skipped_without_measured_motion(self):
        result={**self.result,'actions':self.result['actions'].copy()}
        result['actions'][2,6]=20  # 120 physical degrees; never occurred in feedback.
        with self.assertRaisesRegex(ValueError,'not traversed'):self.stitch(result=result)

    def test_sign_and_gripper_scale_are_applied_exactly_once(self):
        physical=self.physical.copy();physical[:,2]=np.arange(1,17)*.25
        physical[:,6]=np.arange(1,17)*3
        result={**self.result,'actions':physical/self.directions}
        history=[(i,np.array([0,i*.5,i*.25,0,0,0,i*3.])) for i in range(9)]
        actions,info=self.stitch(result=result,observed=history[-1][1],history=history)
        self.assertEqual(info['skipped_prefix'],8)
        np.testing.assert_array_equal(actions,result['actions'][8:])

    def test_paused_generation_and_expired_response_are_rejected(self):
        for kw in (dict(generation=3),dict(now=12),dict(now=9)):
            with self.subTest(kw=kw),self.assertRaises(ValueError):self.stitch(**kw)

    def test_missing_history_cannot_align_moving_observation(self):
        with self.assertRaisesRegex(ValueError,'Missing feedback history'):self.stitch(history=self.history[1:])

    def test_off_path_pose_is_rejected(self):
        observed=self.observed.copy();observed[0]=4
        with self.assertRaisesRegex(ValueError,'does not match'):self.stitch(observed=observed)

    def test_nonfinite_state_and_action_are_rejected(self):
        for field,value in [('state',[float('nan')]*7),('actions',np.full((16,7),np.nan))]:
            with self.subTest(field=field),self.assertRaises(ValueError):self.stitch(result={**self.result,field:value})


if __name__=='__main__':unittest.main()
