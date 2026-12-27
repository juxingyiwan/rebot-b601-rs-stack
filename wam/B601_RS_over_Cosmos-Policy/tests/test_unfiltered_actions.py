import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
import types
import unittest

import numpy as np

from episode_guard import EpisodeGuard, accept_unfiltered_chunk
from wire import JOINTS


class UnfilteredActionsTests(unittest.TestCase):
    def test_full_chunk_retained_despite_old_frame_and_moved_state(self):
        actions=np.arange(112,dtype=np.float32).reshape(16,7)
        response=dict(generation=3,actions=actions,captured_monotonic=-100.,state=[100.]*7)
        output=accept_unfiltered_chunk(response,3)
        np.testing.assert_array_equal(output,actions)
        self.assertFalse(np.shares_memory(output,actions))

    def test_old_pause_generation_still_rejected(self):
        with self.assertRaisesRegex(ValueError,'previous run/pause'):
            accept_unfiltered_chunk(dict(generation=1,actions=np.zeros((16,7))),2)

    def test_malformed_and_nonfinite_predictions_still_rejected(self):
        for actions in (np.zeros((15,7)),np.zeros((16,8)),np.full((16,7),np.nan),np.full((16,7),np.inf)):
            with self.subTest(shape=actions.shape),self.assertRaises(ValueError):
                accept_unfiltered_chunk(dict(generation=0,actions=actions),0)

    def test_full_chunk_acceptance_does_not_bypass_motor_bounds(self):
        config=types.SimpleNamespace(joint_directions=dict(zip(JOINTS,[1,1,-1,-1,-1,1,6])),
                                    joint_limits={name:(-180,180) for name in JOINTS})
        raw=np.full((16,7),1000.)
        chunk=accept_unfiltered_chunk(dict(generation=0,actions=raw),0)
        guard=EpisodeGuard(config,np.zeros(7))
        commands,record=guard.apply(chunk[0],np.zeros(7),1/30)
        np.testing.assert_array_equal(list(commands.values()),chunk[0])
        self.assertTrue(np.all(np.abs(record['sent_physical'])==180))
        self.assertTrue(all(record['clipped']))


if __name__=='__main__':unittest.main()
