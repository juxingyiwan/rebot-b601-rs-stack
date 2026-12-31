"""Offline unit tests for B601-RS kinematics, analytical DLS IK, and wholepath planning."""

from __future__ import annotations

import math
import unittest

import numpy as np

from uni_robot_agent.integrations.rebot_b601.config import TcpConfig
from uni_robot_agent.integrations.rebot_b601.kinematics import (
    B601Kinematics,
    gripper_deg_to_opening,
    opening_to_gripper_deg,
    physical_deg_to_urdf_rad,
    pose_distance,
    rot_to_quat_wxyz,
    rot_to_rpy_xyz,
    rotation_exp,
    rpy_xyz_to_rot,
    urdf_rad_to_physical_deg,
)


class RebotB601KinematicsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.kin = B601Kinematics()

    def test_rotation_and_opening_conversions(self) -> None:
        for rpy in ((0.0, 0.0, 0.0), (0.2, -0.35, 0.6), (-0.5, 0.15, -1.1)):
            rot = rpy_xyz_to_rot(rpy)
            np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)
            recovered = rot_to_rpy_xyz(rot)
            np.testing.assert_allclose(recovered, rpy, atol=1e-9)
            quat = rot_to_quat_wxyz(rot)
            self.assertAlmostEqual(sum(x * x for x in quat), 1.0, places=12)

        arm_deg = np.array([15.0, 45.0, 80.0, -20.0, 10.0, -35.0])
        np.testing.assert_allclose(
            physical_deg_to_urdf_rad([0.0, 90.0, 90.0, 0.0, 0.0, 0.0]),
            np.deg2rad([0.0, 90.0, 90.0, 0.0, 0.0, 0.0]),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            urdf_rad_to_physical_deg(physical_deg_to_urdf_rad(arm_deg)),
            arm_deg,
            atol=1e-12,
        )
        self.assertAlmostEqual(opening_to_gripper_deg(0.0), 0.0)
        self.assertAlmostEqual(opening_to_gripper_deg(1.0), 270.0)
        self.assertAlmostEqual(gripper_deg_to_opening(135.0), 0.5)
        with self.assertRaises(ValueError):
            opening_to_gripper_deg(1.2)

    def test_fk_ik_round_trip_and_jacobian(self) -> None:
        configs_deg = (
            [0.0, 45.0, 90.0, 30.0, 0.0, 0.0],
            [25.0, 60.0, 100.0, -20.0, 15.0, -40.0],
            [-30.0, 35.0, 75.0, 45.0, -25.0, 60.0],
        )
        for cfg_deg in configs_deg:
            q_true = physical_deg_to_urdf_rad(cfg_deg)
            target = self.kin.fk(q_true)
            # Perturb seed slightly so IK actually solves.
            seed = np.clip(q_true + np.array([0.08, -0.07, 0.09, -0.06, 0.05, -0.08]), self.kin.q_low, self.kin.q_high)
            res = self.kin.solve_ik(target, seed)
            self.assertTrue(res.ok, f"IK failed for {cfg_deg}: {res}")
            self.assertLess(res.pos_error_m, 0.002)
            self.assertLess(res.rot_error_rad, 0.02)

        # Compare analytical Jacobian against finite differences at a mid-workspace pose.
        q_mid = physical_deg_to_urdf_rad([10.0, 50.0, 95.0, 20.0, -10.0, 15.0])
        jac = self.kin.jacobian(q_mid)
        eps = 1e-6
        t0 = self.kin.fk(q_mid)
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            t1 = self.kin.fk(q_mid + dq)
            fd_lin = (t1[:3, 3] - t0[:3, 3]) / eps
            np.testing.assert_allclose(jac[:3, i], fd_lin, atol=1e-5)

    def test_in_place_wrist_rotation_coaxiality(self) -> None:
        q_start = physical_deg_to_urdf_rad([0.0, 55.0, 95.0, 20.0, 0.0, -20.0])
        t_start = self.kin.fk(q_start)
        # Rotate 60 deg purely about the local tool axis (column 0 of nominal gripper_end frame).
        rot_axis_world = t_start[:3, :3] @ np.array([1.0, 0.0, 0.0])
        t_target = t_start.copy()
        t_target[:3, :3] = rotation_exp(math.radians(60.0) * rot_axis_world) @ t_start[:3, :3]

        plan = self.kin.plan_cartesian_path(
            q_start, t_target, gripper_deg=120.0, max_segments=12, segment_m=0.05
        )
        self.assertTrue(plan.ok, f"Coaxial rotation path failed: {plan}")
        self.assertGreaterEqual(len(plan.waypoints_urdf_rad), 4)
        for q_wp in plan.waypoints_urdf_rad:
            dp, _ = pose_distance(t_start, self.kin.fk(q_wp))
            self.assertLess(dp, 0.002)

    def test_unreachable_and_budget_rejection(self) -> None:
        q_start = physical_deg_to_urdf_rad([0.0, 45.0, 90.0, 20.0, 0.0, 0.0])
        t_start = self.kin.fk(q_start)

        t_far = t_start.copy()
        t_far[0, 3] = 3.5  # Exceeds max_segments * segment_m = 2.4 m travel budget
        plan_far = self.kin.plan_cartesian_path(
            q_start, t_far, gripper_deg=100.0, max_segments=24, segment_m=0.10
        )
        self.assertFalse(plan_far.ok)
        self.assertEqual(plan_far.reason, "travel_budget_exceeded")

        t_bad = t_start.copy()
        t_bad[:3, 3] = np.array([0.85, 0.0, 0.40])
        plan_bad = self.kin.plan_cartesian_path(
            q_start, t_bad, gripper_deg=100.0, max_segments=24, segment_m=0.05
        )
        self.assertFalse(plan_bad.ok)
        self.assertIn(plan_bad.reason, ("ik_no_convergence", "travel_budget_exceeded", "joint_jump_exceeded"))

        plan_grip = self.kin.plan_cartesian_path(
            q_start, t_start, gripper_deg=290.0, max_segments=5, segment_m=0.05
        )
        self.assertFalse(plan_grip.ok)
        self.assertEqual(plan_grip.reason, "gripper_out_of_limits")

    def test_plan_front_retreat_and_tcp_offset(self) -> None:
        # At zero, gripper_end +X is well inside 0.47 m.
        self.assertEqual(self.kin.plan_front_retreat([0.0] * 6), ())

        # Extended arm configuration past +X = 0.50 m in the true 1:1 URDF sign convention.
        extended = [0.0, 90.0, 90.0, 0.0, 0.0, 0.0]
        p_ext = self.kin.fk_flange(physical_deg_to_urdf_rad(extended))[:3, 3]
        self.assertGreater(float(p_ext[0]), 0.50)
        self.assertGreater(float(p_ext[2]), 0.40)
        wps = self.kin.plan_front_retreat(extended, forward_limit_m=0.50, clearance_m=0.03)
        self.assertGreater(len(wps), 0)
        x_end = float(self.kin.fk_flange(physical_deg_to_urdf_rad(wps[-1]))[0, 3])
        self.assertLessEqual(x_end, 0.47 + 1e-6)

        kin_tcp = B601Kinematics(tcp=TcpConfig(offset_xyz_m=(0.05, 0.0, 0.0)))
        diff = np.linalg.norm(kin_tcp.fk(np.zeros(6))[:3, 3] - self.kin.fk(np.zeros(6))[:3, 3])
        self.assertAlmostEqual(float(diff), 0.05, places=6)

        # Laterally extended pose may start inside +X <= 0.47 m yet swing past safe_x during Stage 1 pan->0.
        lateral = [70.0, 90.0, 90.0, 0.0, 0.0, 0.0]
        x_lat_start = float(self.kin.fk_flange(physical_deg_to_urdf_rad(lateral))[0, 3])
        self.assertLessEqual(x_lat_start, 0.47)
        x_lat_stage1_end = float(self.kin.fk_flange(physical_deg_to_urdf_rad([0.0, 90.0, 90.0, 0.0, 0.0, 0.0]))[0, 3])
        self.assertGreater(x_lat_stage1_end, 0.47)
        wps_lat = self.kin.plan_front_retreat(lateral, forward_limit_m=0.50, clearance_m=0.03)
        self.assertGreater(len(wps_lat), 0)
        end_lat = wps_lat[-1]
        self.assertLess(float(end_lat[1]), 90.0)
        self.assertLess(float(end_lat[2]), 90.0)
        x_lat_end = float(self.kin.fk_flange(physical_deg_to_urdf_rad(end_lat))[0, 3])
        self.assertLessEqual(x_lat_end, 0.47 + 1e-6)
        s1_end = end_lat.copy()
        s1_end[[0, 3, 4, 5]] = 0.0
        s1_peak = max(
            float(self.kin.fk_flange(physical_deg_to_urdf_rad(end_lat + (s1_end - end_lat) * (k / 20.0)))[0, 3])
            for k in range(21)
        )
        self.assertLessEqual(s1_peak, 0.47 + 1e-6)

        # Unsolvable forward retreat must raise ValueError instead of appending out-of-bounds waypoints.
        with self.assertRaises(ValueError):
            self.kin.plan_front_retreat([0.0, 90.0, 90.0, 0.0, 0.0, 0.0], forward_limit_m=0.01, clearance_m=0.05)


if __name__ == "__main__":
    unittest.main()
