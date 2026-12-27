"""Continuous interpolation contracts, using synthetic targets only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
from chunk_smoothing import ChunkSmoother

D = np.array([1., 1., -1., -1., -1., 1., 6.])
L = np.array([[-145, 145], [0, 170], [0, 200], [-80, 90],
              [-90, 90], [-130, 130], [0, 270]])
V = np.array([75.]*6 + [180.]); A = np.array([300.]*6 + [720.])


class ChunkSmoothingTests(unittest.TestCase):
    def make(self, raw):
        return ChunkSmoother(np.zeros(7), D, L, V, A, raw)

    def check_curve(self, s):
        expected = np.clip(s.waypoints*D, *L.T)
        for i, end in enumerate(s.ends):
            q, v, a, _, _ = s.sample(end)
            np.testing.assert_allclose(q, expected[i], atol=1e-10)
            np.testing.assert_allclose(a, 0., atol=1e-8)
            if i+1 < len(s.ends):
                before = s.sample(end-1e-8); after = s.sample(end+1e-8)
                np.testing.assert_allclose(before[1], after[1], atol=1e-5)
                np.testing.assert_allclose(before[2], after[2], atol=1e-3)
        for t in np.linspace(0, s.duration, 1501):
            q, v, a, i, _ = s.sample(t)
            self.assertTrue(np.all(np.abs(v) <= V+1e-7))
            self.assertTrue(np.all(np.abs(a) <= A+1e-7))
            self.assertTrue(np.all(q >= np.minimum(s.knots[i], s.knots[i+1])-1e-8))
            self.assertTrue(np.all(q <= np.maximum(s.knots[i], s.knots[i+1])+1e-8))
        for t in (0., s.duration, s.duration+1):
            np.testing.assert_allclose(s.sample(t)[1], 0., atol=1e-9)
            np.testing.assert_allclose(s.sample(t)[2], 0., atol=1e-9)

    def test_random_reversal_clipping_duplicate_and_gripper_scale(self):
        rng = np.random.default_rng(920)
        for _ in range(8):
            raw = rng.uniform(-200, 200, (16, 7)); raw[:, 6] /= 6
            raw[4] = raw[3]
            s = self.make(raw); self.check_curve(s)
            np.testing.assert_array_equal(s.goals, np.clip(raw*D, *L.T))

    def test_same_direction_knots_keep_moving(self):
        raw = np.zeros((8, 7)); raw[:, 1] = np.arange(1, 9)*2.
        s = self.make(raw); self.check_curve(s)
        self.assertTrue(all(s.sample(t)[1][1] > 0 for t in s.ends[:-1]))
        legacy = sum(max(1/30, 1.875*2/75, np.sqrt(10/np.sqrt(3)*2/300)) for _ in range(8))
        self.assertLess(s.duration, .8*legacy)

    def test_reversing_joint_stops_without_stopping_other_joints(self):
        raw = np.zeros((3, 7)); raw[:, 0] = [2, 4, 1]; raw[:, 1] = [2, 4, 6]
        s = self.make(raw); self.check_curve(s)
        v = s.sample(s.ends[1])[1]
        self.assertAlmostEqual(v[0], 0., places=9); self.assertGreater(v[1], 0.)

    def test_irregular_ticks_carry_time_and_report_every_crossed_knot(self):
        raw = np.zeros((16, 7)); raw[:, 1] = np.arange(1, 17)*.01
        s = self.make(raw); crossed = []; prev = s.position.copy()
        prev_v = np.zeros(7); prev_dt = 1/30
        for n in range(1000):
            dt = [.027, .12, .033, .054][n % 4]
            command, info = s.step(dt); q = command*D
            v = (q-prev)/dt
            self.assertTrue(np.all(np.abs(v) <= V+1e-7))
            self.assertTrue(np.all(np.abs(v-prev_v)/((dt+prev_dt)/2) <= A+1e-6))
            crossed += info['completed_waypoint_indices']
            prev, prev_v, prev_dt = q, v, dt
            if info['chunk_complete']: break
        self.assertEqual(crossed, list(range(16)))
        np.testing.assert_allclose(q, raw[-1]*D, atol=1e-12)
        _, info = s.step(1/30)
        self.assertEqual(info['completed_waypoint_indices'], [])

    def test_invalid_inputs_and_no_mutation(self):
        raw = np.ones((8, 7)); s = self.make(raw); raw[:] = 999
        np.testing.assert_array_equal(s.waypoints, np.ones((8, 7)))
        for bad in [np.zeros((0, 7)), np.zeros((17, 7)), np.zeros((8, 6)), np.full((8, 7), np.nan)]:
            with self.assertRaises(ValueError): self.make(bad)
        for dt in [0, -.1, .151, np.nan, np.inf]:
            with self.assertRaises(ValueError): s.step(dt)

    def test_preserve_large_endpoint_even_when_more_than_25_percent_slower(self):
        raw = np.tile([100.,160.,-180.,60.,-70.,120.,40.],(16,1))
        s = self.make(raw)
        self.assertGreater(s.duration,1.25*16/30)
        for _ in range(20):command,info = s.step(1/30)
        self.assertFalse(info['chunk_complete'])
        for _ in range(5000):
            command,info = s.step(1/30)
            if info['chunk_complete']:break
        self.assertTrue(info['chunk_complete'])
        np.testing.assert_allclose(command*D,np.clip(raw[-1]*D,*L.T),atol=1e-12)
        self.assertTrue(s.summary['endpoint_preserved'])
        np.testing.assert_array_equal(s.summary['endpoint_error_deg'],np.zeros(7))

    def test_every_prefix_finishes_at_its_own_endpoint_without_tail_or_double_scaling(self):
        for n in range(1,17):
            with self.subTest(horizon=n):
                raw = np.zeros((16,7));raw[:,1] = np.arange(16)*.15
                raw[:,6] = np.linspace(5.,10.,16)
                s = self.make(raw[:n])
                consumed=[]
                for _ in range(5000):
                    command,info = s.step(.033)
                    consumed+=info['completed_waypoint_indices']
                    if info['chunk_complete']:break
                self.assertTrue(info['chunk_complete'])
                self.assertEqual(consumed,list(range(n)))
                np.testing.assert_allclose(command,raw[n-1],atol=1e-12)
                np.testing.assert_allclose(info['target_velocity_deg_s'],0,atol=1e-12)
                np.testing.assert_allclose(info['target_acceleration_deg_s2'],0,atol=1e-12)


if __name__ == '__main__':
    unittest.main()
