"""Offline unit tests for B601-RS safety primitives and FakeB601Hardware FSM."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uni_robot_agent.integrations.rebot_b601.config import (
    JOINTS,
    PHYSICAL_LIMITS_DEG,
    CameraSpec,
    CamerasConfig,
    StationConfig,
    ThermalConfig,
    TrackingConfig,
)
from uni_robot_agent.integrations.rebot_b601.hardware.fake import FakeB601Hardware
from uni_robot_agent.integrations.rebot_b601.safety import (
    CoordinatedTarget,
    HomingTimeout,
    SafetyError,
    ThermalGuard,
    TrackingError,
    TrackingGovernor,
    ZeroGripperServo,
    normalize_measured_boundary,
    validate_mit_torque,
)


def make_test_cfg() -> StationConfig:
    return StationConfig(
        robot_id="follower1",
        motor_identities={str(i): f"000000000000000{i}" for i in range(1, 8)},
        calibration_dir=str(Path(tempfile.gettempdir()) / "fake_cal"),
        cameras=CamerasConfig(
            front=CameraSpec(device="/dev/null"),
            side=CameraSpec(device="/dev/null"),
        ),
    )


class RebotB601SafetyTest(unittest.TestCase):
    def test_thermal_guard_boundaries_debounce_and_sentinel_isolation(self) -> None:
        default_cfg = ThermalConfig()
        self.assertEqual(default_cfg.startup_max_c, 115.0)
        self.assertEqual(default_cfg.auto_home_c, 115.0)
        self.assertEqual(default_cfg.hard_disable_c, 125.0)
        self.assertEqual(default_cfg.debounce_frames, 5)
        with self.assertRaises(ValueError):
            ThermalConfig(startup_max_c=116.0, auto_home_c=116.0, hard_disable_c=125.0)

        guard = ThermalGuard(default_cfg)
        base = {j: 35.0 for j in JOINTS}

        # Stateless evaluate() boundaries.
        self.assertEqual(guard.evaluate({**base, "elbow_flex": 114.9}).action, "ok")
        self.assertTrue(guard.startup_allowed({**base, "elbow_flex": 114.9}))
        self.assertEqual(guard.evaluate({**base, "elbow_flex": 115.0}).action, "auto_home")
        self.assertFalse(guard.startup_allowed({**base, "elbow_flex": 115.0}))
        self.assertEqual(guard.evaluate({**base, "elbow_flex": 124.9}).action, "auto_home")
        self.assertEqual(guard.evaluate({**base, "elbow_flex": 125.0}).action, "emergency_disable")

        # Signed-driver -20 C reading must never mask real high CAN temperature.
        status = guard.evaluate(
            {**base, "wrist_roll": -20.0},
            can_temps={**base, "wrist_roll": 116.5},
        )
        self.assertEqual(status.action, "auto_home")
        self.assertAlmostEqual(status.peak_c, 116.5)
        self.assertIn("sdk:wrist_roll", status.compat_readings)

        # Single-frame 128 C spike or 255 C CAN glitch must not trip debounced guard.
        spike = guard.evaluate_debounced({**base, "shoulder_lift": 128.0})
        self.assertEqual(spike.action, "ok")
        self.assertEqual(spike.raw_action, "emergency_disable")
        self.assertEqual(spike.consecutive_over_limit, 1)
        recovered = guard.evaluate_debounced({**base, "shoulder_lift": 54.0})
        self.assertEqual(recovered.action, "ok")
        self.assertEqual(recovered.consecutive_over_limit, 0)

        glitch = guard.evaluate_debounced({**base, "shoulder_lift": 255.0})
        self.assertEqual(glitch.action, "ok")
        self.assertIn("sdk:shoulder_lift", glitch.glitch_readings)
        guard.evaluate_debounced({**base, "shoulder_lift": 54.0})

        # 4 consecutive frames at 116 C remain ok; 5th frame triggers auto_home with peak_joint.
        for frame in range(1, 5):
            st = guard.evaluate_debounced({**base, "shoulder_lift": 116.0})
            self.assertEqual(st.action, "ok")
            self.assertEqual(st.consecutive_over_limit, frame)
        st5 = guard.evaluate_debounced({**base, "shoulder_lift": 116.0})
        self.assertEqual(st5.action, "auto_home")
        self.assertEqual(st5.peak_joint, "sdk:shoulder_lift")
        self.assertEqual(st5.consecutive_over_limit, 5)

        # 5 consecutive implausible 255 C glitches trigger auto_home (not mid-air disable).
        guard.reset_debounce()
        for _ in range(4):
            self.assertEqual(guard.evaluate_debounced({**base, "shoulder_lift": 255.0}).action, "ok")
        st_g = guard.evaluate_debounced({**base, "shoulder_lift": 255.0})
        self.assertEqual(st_g.action, "auto_home")
        self.assertIn("sdk:shoulder_lift", st_g.glitch_readings)

    def test_tracking_governor_and_coordinated_target(self) -> None:
        motion = CoordinatedTarget([0.0] * 7, [30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60.0], [30.0] * 6 + [60.0])
        self.assertAlmostEqual(motion.duration_s, 1.0, places=6)
        mid, done = motion.advance(0.5)
        self.assertFalse(done)
        self.assertAlmostEqual(mid[0], 15.0, places=6)
        self.assertAlmostEqual(mid[6], 30.0, places=6)

        gov = TrackingGovernor(TrackingConfig(soft_error_deg=25.0, hard_error_deg=40.0, max_wait_s=1.0))
        scale, limited = gov.limit([0.0] * 7, [20.0] + [0.0] * 6, [0.0] * 7, 1.0 / 30.0)
        self.assertEqual(scale, 1.0)
        self.assertFalse(limited)

        scale_soft, limited_soft = gov.limit([28.0] + [0.0] * 6, [30.0] + [0.0] * 6, [0.0] * 7, 1.0 / 30.0)
        self.assertTrue(limited_soft)
        self.assertLess(scale_soft, 1.0)

        with self.assertRaises(TrackingError):
            gov.check_hold([45.0] + [0.0] * 6, [0.0] * 7)

    def test_zero_servo_boundary_and_torque_guard(self) -> None:
        servo = ZeroGripperServo()
        u1 = servo.correct(0.5, 0.0, 0.2, 0.0, 3.5, 1.0)
        u2 = servo.correct(0.5, 0.0, 0.2, 0.0, 3.5, 1.03)
        self.assertLessEqual(abs(u1), 3.5)
        self.assertLess(u2, u1)

        snapped = normalize_measured_boundary([0.0, -1.005, 0.0, 0.0, 0.0, 0.0, 270.005], PHYSICAL_LIMITS_DEG)
        self.assertEqual(snapped[1], -1.0)
        self.assertEqual(snapped[6], 270.0)
        untouched = normalize_measured_boundary([0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0], PHYSICAL_LIMITS_DEG)
        self.assertEqual(untouched[1], -1.5)

        est = validate_mit_torque("shoulder_pan", 0.1, 0.0, 60.0, 3.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(est, 6.0)
        with self.assertRaises(SafetyError):
            validate_mit_torque("gripper", 0.5, 0.0, 20.0, 1.0, 0.0, 0.0, 0.0)

    def test_fake_hardware_lifecycle_and_release_before_home(self) -> None:
        cfg = make_test_cfg()
        hw = FakeB601Hardware(cfg, initial_deg=(10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 100.0))
        hw.open_observation()
        hw.enable()
        self.assertTrue(hw.startup_homed)
        self.assertTrue(all(abs(v) < 1e-6 for v in hw.read_state().physical_deg))

        receipt = hw.execute_joint_trajectory([[0.0, 45.0, 90.0, 0.0, 0.0, -30.0, 90.0]])
        self.assertTrue(receipt.ok)
        report = hw.safe_shutdown("normal_finish")
        self.assertEqual(report.homing, "completed")
        self.assertTrue(report.gripper_released)
        self.assertEqual(report.disable, "verified_mode0")
        self.assertTrue(all(m == 0 for m in report.verified_modes.values()))
        self.assertIn("release_gripper_before_home", hw.shutdown_events)

    def test_fake_hardware_thermal_auto_home_and_never_skip_homing(self) -> None:
        cfg = make_test_cfg()
        hw = FakeB601Hardware(cfg)
        hw.open_observation()
        hw.enable()

        hw.inject_temperature("wrist_roll", 116.0)
        res = hw.execute_joint_trajectory([[0.0, 15.0, 15.0, 0.0, 0.0, 0.0, 50.0]])
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "thermal_auto_home")
        self.assertTrue(hw.shutdown_requested.is_set())
        self.assertEqual(hw.fault_diagnostics["peak_joint"], "sdk:wrist_roll")
        rep1 = hw.safe_shutdown("thermal_auto_home")
        self.assertEqual(rep1.homing, "completed")
        self.assertEqual(rep1.disable, "verified_mode0")

        hw2 = FakeB601Hardware(cfg)
        hw2.open_observation()
        hw2.enable()
        hw2.inject_temperature("wrist_roll", 126.0)
        res2 = hw2.execute_joint_trajectory([[0.0, 15.0, 15.0, 0.0, 0.0, 0.0, 50.0]])
        self.assertFalse(res2.ok)
        self.assertEqual(res2.reason, "thermal_emergency_disable")
        rep2 = hw2.safe_shutdown("thermal_emergency_disable")
        self.assertEqual(rep2.homing, "completed")
        self.assertEqual(rep2.disable, "verified_mode0")

        hw3 = FakeB601Hardware(cfg)
        hw3.open_observation()
        hw3.enable()
        hw3.inject_temperature("shoulder_lift", 255.0)
        hw3.thermal.evaluate_debounced(hw3.temps, hw3.can_temps)
        hw3.inject_temperature("shoulder_lift", 45.0)
        res3 = hw3.execute_joint_trajectory([[0.0, 15.0, 15.0, 0.0, 0.0, 0.0, 50.0]])
        self.assertTrue(res3.ok)

        hw3.inject_homing_failure("simulated_timeout")
        rep3 = hw3.safe_shutdown("operator_signal")
        self.assertEqual(rep3.homing, "failed")
        self.assertEqual(rep3.disable, "held_off_zero")
        self.assertTrue(all(m == 2 for m in rep3.verified_modes.values()))
        self.assertTrue(hw3.enabled)

    def test_real_safe_shutdown_holds_off_zero_until_operator_confirm(self) -> None:
        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware

        cfg = make_test_cfg()
        modes = {j: 0 for j in JOINTS}

        hw = RealB601Hardware(cfg)
        hw._enabled = True
        hw._ever_enabled = True
        call_order: list[str] = []

        def fake_hold(reason, hold_deg):
            call_order.append("hold")

        def fake_disable():
            call_order.append("disable")
            return ("verified_mode0", modes, [])

        with (
            patch.object(hw, "_run_home_sequence", side_effect=HomingTimeout("timeout")),
            patch.object(hw, "_is_arm_at_zero", return_value=False),
            patch.object(hw, "_wait_operator_confirm_hold", side_effect=fake_hold) as mock_hold,
            patch.object(hw, "_disable_and_verify_mode0", side_effect=fake_disable) as mock_dis,
            patch.object(hw, "_close_robot_handles", return_value=[]),
            patch.object(hw.cameras, "close"),
        ):
            report = hw.safe_shutdown("thermal_auto_home")
        mock_hold.assert_called_once()
        mock_dis.assert_called_once()
        self.assertEqual(call_order, ["hold", "disable"])
        self.assertEqual(report.homing, "failed")
        self.assertEqual(report.disable, "verified_mode0")

        hw2 = RealB601Hardware(cfg)
        hw2._enabled = True
        hw2._ever_enabled = True
        with (
            patch.object(hw2, "_run_home_sequence", return_value=(True, True)),
            patch.object(hw2, "_is_arm_at_zero", return_value=True),
            patch.object(hw2, "_wait_operator_confirm_hold") as mock_hold2,
            patch.object(hw2, "_disable_and_verify_mode0", return_value=("verified_mode0", modes, [])) as mock_dis2,
            patch.object(hw2, "_close_robot_handles", return_value=[]),
            patch.object(hw2.cameras, "close"),
        ):
            report2 = hw2.safe_shutdown("normal_finish")
        mock_hold2.assert_not_called()
        mock_dis2.assert_called_once()
        self.assertEqual(report2.homing, "completed")
        self.assertTrue(report2.gripper_released)
        self.assertEqual(report2.disable, "verified_mode0")


    def test_uint16_negative_sentinel_isolated_from_glitch_and_never_aborts(self) -> None:
        guard = ThermalGuard(ThermalConfig())
        base = {j: 33.0 for j in JOINTS}
        base["elbow_flex"] = 45.0
        with_sentinel = {**base, "shoulder_lift": 6533.60009765625}

        for _ in range(10):
            status = guard.evaluate_debounced(with_sentinel, can_temps=with_sentinel)
            self.assertEqual(status.action, "ok")
            self.assertEqual(status.glitch_readings, {})
            self.assertEqual(status.compat_readings["sdk:shoulder_lift"], -20.0)
            self.assertAlmostEqual(status.peak_c, 45.0)

        masked_check = guard.evaluate({**with_sentinel, "wrist_roll": 116.0})
        self.assertEqual(masked_check.action, "auto_home")
        self.assertAlmostEqual(masked_check.peak_c, 116.0)
        self.assertEqual(masked_check.compat_readings["sdk:shoulder_lift"], -20.0)

    def test_managed_follower_disables_unguarded_sdk_overheat_interrupt_and_hold_resists_base_exception(self) -> None:
        import os
        import signal
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.hardware.driver import (
            RealB601Hardware,
            _build_managed_follower_class,
        )

        class _StubBase:
            def __init__(self) -> None:
                self.config = object()
                self._in_safe_zero = False

            def _check_motor_temperatures(self, alarm_c, overheat_c, context=""):
                raise KeyboardInterrupt("Overheat detected")

            def mit_output_torque_limit(self, motor, pos_target):
                return 1.0

            def send_action(self):
                if not self._in_safe_zero:
                    self._check_motor_temperatures(115.0, 125.0, context="send_action")
                return True

        hw = RealB601Hardware(make_test_cfg())
        Managed = _build_managed_follower_class(hw, _StubBase)
        stub = Managed()
        self.assertEqual(stub._check_motor_temperatures(115.0, 125.0, context="send_action"), {})
        self.assertTrue(stub.send_action())

        calls = 0

        def flaky_send(_deg):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise KeyboardInterrupt("Overheat detected")
            os.kill(os.getpid(), signal.SIGINT)

        hw._robot = stub
        with patch.object(hw, "_send_physical", side_effect=flaky_send):
            hw._wait_operator_confirm_hold("test_reason", np.zeros(7, dtype=np.float64))
        self.assertGreaterEqual(calls, 3)
        self.assertFalse(stub._in_safe_zero)


    def test_real_homing_two_stage_smooth_without_third_party_safe_zero(self) -> None:
        import time
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        class _ForbiddenSafeZero:
            def safe_zero(self, *args, **kwargs):
                raise AssertionError("third-party safe_zero must not be called")

        cfg = make_test_cfg()
        hw = RealB601Hardware(cfg)
        hw._robot = _ForbiddenSafeZero()
        # Pose at lift=108 deg starts at x=0.302 m yet Stage 1 (pan/wrist -> 0) sweeps to x=0.593 m > 0.47 m.
        sweeping_pose = np.array([22.8, 108.0, 83.0, -65.5, -0.2, 80.6, 150.0], dtype=np.float64)
        self.assertGreater(
            len(
                hw.kinematics.plan_front_retreat(
                    sweeping_pose,
                    forward_limit_m=cfg.shutdown.front_home_limit_m,
                    clearance_m=cfg.shutdown.front_home_clearance_m,
                )
            ),
            0,
        )

        # Safe pose at lift=75 deg keeps Stage 1 peak +X at 0.464 m <= 0.47 m (no front retreat needed).
        state = np.array([22.8, 75.0, 83.0, -65.5, -0.2, 80.6, 150.0], dtype=np.float64)
        cmds: list[np.ndarray] = []

        def fake_poll() -> HardwareSnapshot:
            temps = {j: 35.0 for j in JOINTS}
            return HardwareSnapshot(
                physical_deg=tuple(float(v) for v in state),
                motor_temperature_c=temps,
                can_motor_temperature_c=temps,
                temperature_max_c=35.0,
                captured_wall_s=time.time(),
            )

        def fake_send(target: np.ndarray) -> None:
            arr = np.asarray(target, dtype=np.float64).copy()
            cmds.append(arr)
            state[:] = arr

        retreat_wps = hw.kinematics.plan_front_retreat(
            state,
            forward_limit_m=cfg.shutdown.front_home_limit_m,
            clearance_m=cfg.shutdown.front_home_clearance_m,
        )
        self.assertEqual(retreat_wps, ())

        start_arm = state[:6].copy()
        with (
            patch.object(hw, "_poll_snapshot", side_effect=fake_poll),
            patch.object(hw, "_send_physical", side_effect=fake_send),
            patch("uni_robot_agent.integrations.rebot_b601.hardware.driver.time.sleep", return_value=None),
        ):
            ok, released = hw._run_home_sequence(release_gripper=True, phase="shutdown")

        self.assertTrue(ok)
        self.assertTrue(released)
        self.assertGreater(len(cmds), 100)
        self.assertLessEqual(float(np.max(np.abs(cmds[0][:6] - start_arm))), 1.5)
        for prev, curr in zip(cmds, cmds[1:]):
            self.assertLessEqual(float(np.max(np.abs(curr[:6] - prev[:6]))), 1.5)

        first_stage2_idx = next(
            i for i, cmd in enumerate(cmds) if abs(cmd[1] - 75.0) > 1e-6 or abs(cmd[2] - 83.0) > 1e-6
        )
        for idx in (0, 3, 4, 5):
            self.assertLessEqual(abs(cmds[first_stage2_idx - 1][idx]), 0.1)
        self.assertTrue(np.allclose(state[:6], 0.0, atol=1e-6))
        self.assertLessEqual(abs(state[6]), 0.1)

    def test_refine_gripper_zero_refuses_off_zero_arm(self) -> None:
        import time
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        hw = RealB601Hardware(make_test_cfg())
        temps = {j: 35.0 for j in JOINTS}
        snap = HardwareSnapshot(
            physical_deg=(22.8, 108.0, 83.0, -65.5, -0.2, 80.6, 150.0),
            motor_temperature_c=temps,
            can_motor_temperature_c=temps,
            temperature_max_c=35.0,
            captured_wall_s=time.time(),
        )
        with (
            patch.object(hw, "_poll_snapshot", return_value=snap),
            patch.object(hw, "_send_physical") as mock_send,
        ):
            with self.assertRaises(SafetyError):
                hw._refine_gripper_zero()
            mock_send.assert_not_called()


    def test_managed_follower_blocks_sdk_disable_torque_and_filters_homing_temps(self) -> None:
        from uni_robot_agent.integrations.rebot_b601.hardware.driver import (
            RealB601Hardware,
            _build_managed_follower_class,
        )

        called_disable = False

        class _StubBase:
            def __init__(self) -> None:
                self.config = object()
                self.motors = {}

            def _read_motor_temperatures(self):
                return {
                    "shoulder_pan": 34.0,
                    "shoulder_lift": 6533.60009765625,
                    "elbow_flex": -20.0,
                    "wrist_flex": 255.0,
                    "wrist_yaw": 41.0,
                }

            def disable_torque(self):
                nonlocal called_disable
                called_disable = True

            def mit_output_torque_limit(self, motor, pos_target):
                return 0.5

        hw = RealB601Hardware(make_test_cfg())
        Managed = _build_managed_follower_class(hw, _StubBase)
        inst = Managed()
        with self.assertRaises(SafetyError):
            inst.disable_torque()
        self.assertFalse(called_disable)

        hw._in_homing = True
        self.assertEqual(inst._read_motor_temperatures(), {})
        hw._in_homing = False
        self.assertEqual(
            inst._read_motor_temperatures(),
            {"shoulder_pan": 34.0, "wrist_yaw": 41.0},
        )

    def test_run_home_sequence_delegates_to_homing_client_dir_without_outer_alarm(self) -> None:
        import signal
        import tempfile
        import time
        from pathlib import Path
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.config import ShutdownConfig
        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        with tempfile.TemporaryDirectory() as tmp:
            stub_path = Path(tmp) / "startup_home.py"
            stub_path.write_text(
                "import signal\n"
                "def home_before_policy(robot, monitor, event, result, *, gripper_speed_deg_s=60., publish=None, phase='startup'):\n"
                "    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)\n"
                "    pos, status = monitor.snapshot()\n"
                "    assert status['temperature_max'] == 45.0\n"
                "    assert float(pos[6]) >= 220.0\n"
                "    robot._set_zero()\n"
                "    result.update(ok=True, zero_verified=True, phase=phase)\n"
                "    event(f'{phase}_home_complete', measured=[0.0]*7)\n"
                "    return [0.0]*7\n",
                encoding="utf-8",
            )
            cfg = make_test_cfg().model_copy(
                update={"shutdown": ShutdownConfig(homing_client_dir=tmp)}
            )
            hw = RealB601Hardware(cfg)
            state = np.array([20.0, 80.0, 60.0, -40.0, 0.0, 30.0, 140.0], dtype=np.float64)

            class _StubRobot:
                def _set_zero(self):
                    state[:] = 0.0

            hw._robot = _StubRobot()

            def fake_poll() -> HardwareSnapshot:
                temps = {j: 33.0 for j in JOINTS}
                temps["elbow_flex"] = 45.0
                temps["shoulder_lift"] = 6533.60009765625
                return HardwareSnapshot(
                    physical_deg=tuple(float(v) for v in state),
                    motor_temperature_c=temps,
                    can_motor_temperature_c=temps,
                    temperature_max_c=45.0,
                    captured_wall_s=time.time(),
                )

            def fake_send(target: np.ndarray) -> None:
                state[:] = np.asarray(target, dtype=np.float64)

            with (
                patch.object(hw, "_poll_snapshot", side_effect=fake_poll),
                patch.object(hw, "_send_physical", side_effect=fake_send),
                patch("uni_robot_agent.integrations.rebot_b601.hardware.driver.time.sleep", return_value=None),
            ):
                ok, released = hw._run_home_sequence(release_gripper=True, phase="shutdown")

            self.assertTrue(ok)
            self.assertTrue(released)
            self.assertTrue(hw.last_homing_result.get("ok"))
            self.assertEqual(hw.last_homing_result.get("phase"), "shutdown")

    def test_cosmos_policy_client_homing_integration_when_present(self) -> None:
        import logging
        import os
        import time
        from pathlib import Path
        from types import SimpleNamespace
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.config import DIRECTIONS, ShutdownConfig
        from uni_robot_agent.integrations.rebot_b601.hardware.driver import (
            RealB601Hardware,
            _build_managed_follower_class,
        )
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        client_dir_env = os.environ.get("B601_HOMING_CLIENT_DIR", "")
        client_dir = Path(client_dir_env).expanduser() if client_dir_env else None
        if client_dir is None or not (client_dir / "startup_home.py").is_file():
            self.skipTest(
                "Set B601_HOMING_CLIENT_DIR to a checkout with startup_home.py to run this integration test"
            )

        cfg = make_test_cfg().model_copy(
            update={"shutdown": ShutdownConfig(homing_client_dir=str(client_dir))}
        )
        hw = RealB601Hardware(cfg)
        state = np.array([22.8, 108.0, 83.0, -65.5, -0.2, 80.6, 150.0], dtype=np.float64)
        dirs = np.asarray(DIRECTIONS, dtype=np.float64)

        class _FakeMotor:
            def get_state(self):
                return SimpleNamespace(pos=float(np.deg2rad(state[6] / dirs[6])), vel=0.0)

        class _MockFollowerBase:
            def __init__(self) -> None:
                self.config = SimpleNamespace(
                    joint_directions=dict(zip(JOINTS, DIRECTIONS)),
                    joint_limits=dict(zip(JOINTS, PHYSICAL_LIMITS_DEG)),
                    gripper_mit_hold_torque_limit=1.0,
                    gripper_mit_torque_limit=3.5,
                )
                self.motors = {"gripper": _FakeMotor()}

            def _read_motor_temperatures(self):
                return {**{j: 35.0 for j in JOINTS}, "shoulder_lift": 6533.60009765625}

            def disable_torque(self):
                raise AssertionError("disable_torque must never be called during homing")

            def mit_output_torque_limit(self, motor, pos_target):
                return 0.0

            def send_action(self, action):
                out = {}
                for j, d in zip(JOINTS, DIRECTIONS):
                    phys = float(action[f"{j}.pos"]) * d
                    out[f"{j}.pos"] = phys
                state[:] = [out[f"{j}.pos"] for j in JOINTS]
                return out

            def safe_zero(self, step_interval_s=0.02, exit_on_complete=True):
                assert self._read_motor_temperatures() == {}
                state[:6] = 0.0
                logging.getLogger("lerobot_robot_seeed_b601.seeed_b601_follower").info("safe_zero done.")

        Managed = _build_managed_follower_class(hw, _MockFollowerBase)
        hw._robot = Managed()

        def fake_poll() -> HardwareSnapshot:
            temps = {**{j: 35.0 for j in JOINTS}, "shoulder_lift": 6533.60009765625}
            return HardwareSnapshot(
                physical_deg=tuple(float(v) for v in state),
                motor_temperature_c=temps,
                can_motor_temperature_c=temps,
                temperature_max_c=35.0,
                captured_wall_s=time.time(),
            )

        def fake_send(target: np.ndarray) -> None:
            state[:] = np.asarray(target, dtype=np.float64)

        real_sleep = time.sleep
        with (
            patch.object(hw, "_poll_snapshot", side_effect=fake_poll),
            patch.object(hw, "_send_physical", side_effect=fake_send),
            patch("time.sleep", side_effect=lambda s: real_sleep(min(float(s), 0.005))),
        ):
            ok, released = hw._run_home_sequence(release_gripper=True, phase="shutdown")

        self.assertTrue(ok)
        self.assertTrue(released)
        self.assertTrue(hw.last_homing_result.get("ok"))
        self.assertTrue(hw.last_homing_result.get("zero_verified"))
        self.assertTrue(np.allclose(state[:6], 0.0, atol=1e-3))

    def test_servo_loop_zero_gap_hold_on_fault_and_unexpected_mode0_detection(self) -> None:
        import threading
        import time
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        hw = RealB601Hardware(make_test_cfg())
        hw._enabled = True
        held_pose = np.array([12.0, 45.0, 40.0, -20.0, 0.0, 10.0, 120.0], dtype=np.float64)
        hw._command_phys = held_pose.copy()
        send_count = 0

        def fake_poll() -> HardwareSnapshot:
            temps = {j: 35.0 for j in JOINTS}
            modes = {j: (0 if j == "shoulder_lift" else 2) for j in JOINTS}
            return HardwareSnapshot(
                physical_deg=tuple(float(v) for v in held_pose),
                motor_temperature_c=temps,
                can_motor_temperature_c=temps,
                temperature_max_c=35.0,
                modes=modes,
                captured_wall_s=time.time(),
            )

        def fake_send(target: np.ndarray) -> None:
            nonlocal send_count
            send_count += 1
            self.assertTrue(np.allclose(target, held_pose))
            if send_count >= 5:
                hw._stop_servo.set()

        with (
            patch.object(hw, "_poll_snapshot", side_effect=fake_poll),
            patch.object(hw, "_send_physical", side_effect=fake_send),
        ):
            t = threading.Thread(target=hw._servo_loop, daemon=True)
            t.start()
            t.join(timeout=3.0)
            self.assertFalse(t.is_alive())

        self.assertEqual(hw.fault_reason, "motor_unexpected_disable")
        self.assertTrue(hw.shutdown_requested.is_set())
        self.assertEqual(hw.fault_diagnostics["consecutive_mode0"], 3)
        self.assertGreaterEqual(send_count, 5)

    def test_safe_shutdown_never_fabricates_zero_hold_pose(self) -> None:
        import numpy as np

        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware

        hw = RealB601Hardware(make_test_cfg())
        hw._enabled = True
        hw._ever_enabled = True
        actual_pose = np.array([20.0, 80.0, 60.0, -40.0, 0.0, 30.0, 120.0], dtype=np.float64)
        hw._command_phys = actual_pose.copy()
        captured_hold: list[np.ndarray | None] = []

        def fake_hold(_reason, hold_deg):
            captured_hold.append(None if hold_deg is None else hold_deg.copy())

        with (
            patch.object(hw, "_run_home_sequence", side_effect=HomingTimeout("timeout")),
            patch.object(hw, "_poll_snapshot", side_effect=RuntimeError("CAN lost")),
            patch.object(hw, "_is_arm_at_zero", return_value=False),
            patch.object(hw, "_wait_operator_confirm_hold", side_effect=fake_hold),
            patch.object(hw, "_disable_and_verify_mode0", return_value=("verified_mode0", {j: 0 for j in JOINTS}, [])),
            patch.object(hw, "_close_robot_handles", return_value=[]),
            patch.object(hw.cameras, "close"),
        ):
            hw.safe_shutdown("homing_failed")

        self.assertEqual(len(captured_hold), 1)
        self.assertIsNotNone(captured_hold[0])
        self.assertTrue(np.allclose(captured_hold[0], actual_pose))

    def test_validate_disabled_samples_whitelist_and_motor3_asymmetry(self) -> None:
        from uni_robot_agent.integrations.rebot_b601.hardware.identity import (
            extract_latched_startup_faults,
            validate_disabled_samples,
        )

        def base_samples() -> dict[int, dict]:
            return {
                mid: {
                    "mode": 0,
                    "vbus": 47.5,
                    "temperature_c": 33.0,
                    "velocity": 0.0,
                    "position_deg": 0.0,
                    "flags": 0,
                    "fault": 0,
                    "warning": 0,
                }
                for mid in range(1, 8)
            }

        samples = base_samples()
        samples[1].update(flags=1, fault=4)
        samples[2].update(flags=1, fault=4)
        samples[3].update(flags=1, fault=6)
        for mid in (4, 5, 6, 7):
            samples[mid].update(flags=3, fault=6)
        validate_disabled_samples(samples, startup_max_c=115.0, allow_latched=True)
        summary = extract_latched_startup_faults(samples)
        self.assertEqual(summary["elbow_flex"], {"motor_id": 3, "flags": 1, "fault": 6})
        with self.assertRaisesRegex(RuntimeError, "unsupported startup fault"):
            validate_disabled_samples(samples, startup_max_c=115.0, allow_latched=False)

        for label, patch_row in (
            ("missing_detail", {"flags": 1, "fault": 0}),
            ("contradiction_uv", {"flags": 1, "fault": 2}),
            ("contradiction_drv", {"flags": 2, "fault": 4}),
            ("extra_flag", {"flags": 4, "fault": 0}),
            ("extra_fault", {"flags": 1, "fault": 8}),
            ("warning", {"flags": 0, "fault": 0, "warning": 1}),
            ("mode_nonzero", {"mode": 2, "flags": 0, "fault": 0}),
            ("detail_without_flag", {"flags": 0, "fault": 6}),
        ):
            with self.subTest(label=label):
                bad = base_samples()
                bad[3].update(patch_row)
                with self.assertRaises(RuntimeError):
                    validate_disabled_samples(bad, startup_max_c=115.0, allow_latched=True)

    def test_clear_disabled_startup_faults_bounded_once_and_refuses_persistent(self) -> None:
        from uni_robot_agent.integrations.rebot_b601.hardware.identity import (
            clear_disabled_startup_faults,
        )

        cfg = make_test_cfg()

        class FakeTelemetry:
            def __init__(self, flags, faults, *, persistent_mid=None, drift_after=None, delay_detail=False):
                self.flags = list(flags)
                self.faults = list(faults)
                self.persistent_mid = persistent_mid
                self.drift_after = drift_after
                self.delay_detail = delay_detail
                self.pending_detail = {}
                self.pos = [0.0] * 7
                self.cleared = []
                self.samples = 0
                self.closed = False

            def sample(self, *, stale_s: float = 0.50):
                self.samples += 1
                if self.drift_after is not None and self.samples >= self.drift_after:
                    self.pos[2] = 1.5
                rows = {}
                for mid in range(1, 8):
                    fault_val = self.faults[mid - 1]
                    if mid in self.pending_detail:
                        left, old_fault = self.pending_detail[mid]
                        fault_val = old_fault
                        if left <= 1:
                            del self.pending_detail[mid]
                        else:
                            self.pending_detail[mid] = (left - 1, old_fault)
                    rows[mid] = {
                        "mode": 0,
                        "vbus": 47.5,
                        "temperature_c": 33.0,
                        "velocity": 0.0,
                        "position_deg": self.pos[mid - 1],
                        "flags": self.flags[mid - 1],
                        "fault": fault_val,
                        "warning": 0,
                    }
                return rows

            def acknowledge(self, mid: int) -> None:
                if mid in self.cleared:
                    raise AssertionError(f"Motor {mid} cleared more than once")
                self.cleared.append(mid)
                if mid == self.persistent_mid:
                    return
                if self.delay_detail:
                    self.pending_detail[mid] = (2, self.faults[mid - 1])
                self.flags[mid - 1] = 0
                self.faults[mid - 1] = 0

            def close(self) -> None:
                self.closed = True

        # Exact observed 7-motor latch pattern including Motor 3 (1/6) and delayed detail clearing.
        rig = FakeTelemetry([1, 1, 1, 3, 3, 3, 3], [4, 4, 6, 6, 6, 6, 6], delay_detail=True)
        res = clear_disabled_startup_faults(
            cfg,
            telemetry_factory=lambda _ch: rig,
            stable_window_s=0.0,
            clear_timeout_s=0.5,
            post_verify_s=0.0,
        )
        self.assertEqual(res["cleared_motor_ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(res["verified_clean"])
        self.assertEqual(rig.cleared, [1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(rig.closed)

        # Already clean: zero clears sent.
        clean_rig = FakeTelemetry([0] * 7, [0] * 7)
        clean_res = clear_disabled_startup_faults(
            cfg,
            telemetry_factory=lambda _ch: clean_rig,
            stable_window_s=0.0,
            clear_timeout_s=0.2,
            post_verify_s=0.0,
        )
        self.assertEqual(clean_res["cleared_motor_ids"], [])
        self.assertEqual(clean_rig.cleared, [])
        self.assertTrue(clean_rig.closed)

        # Persistent Motor 3 fault: sent once, then raises.
        stuck_rig = FakeTelemetry([0, 0, 1, 0, 0, 0, 0], [0, 0, 6, 0, 0, 0, 0], persistent_mid=3)
        with self.assertRaisesRegex(RuntimeError, "Motor 3: latched startup fault persisted"):
            clear_disabled_startup_faults(
                cfg,
                telemetry_factory=lambda _ch: stuck_rig,
                stable_window_s=0.0,
                clear_timeout_s=0.05,
                post_verify_s=0.0,
            )
        self.assertEqual(stuck_rig.cleared, [3])
        self.assertTrue(stuck_rig.closed)

        # Arm drifts > 1.0 deg during pre-clear stability window: raises before sending any clear.
        drift_rig = FakeTelemetry([1, 1, 1, 3, 3, 3, 3], [4, 4, 6, 6, 6, 6, 6], drift_after=2)
        with self.assertRaisesRegex(RuntimeError, "Arm moved"):
            clear_disabled_startup_faults(
                cfg,
                telemetry_factory=lambda _ch: drift_rig,
                stable_window_s=0.05,
                clear_timeout_s=0.2,
                post_verify_s=0.0,
            )
        self.assertEqual(drift_rig.cleared, [])
        self.assertTrue(drift_rig.closed)

    def test_enable_clears_disabled_startup_faults_before_ever_enabled(self) -> None:
        from uni_robot_agent.integrations.rebot_b601.hardware.driver import RealB601Hardware

        hw = RealB601Hardware(make_test_cfg())
        hw._robot = object()
        order: list[str] = []

        def fail_clear(_cfg):
            order.append("clear")
            raise RuntimeError("Motor 3: latched startup fault persisted")

        with (
            patch(
                "uni_robot_agent.integrations.rebot_b601.hardware.driver.clear_disabled_startup_faults",
                side_effect=fail_clear,
            ),
            patch.object(hw, "_enable_without_zero_gate", side_effect=lambda: order.append("enable")),
        ):
            with self.assertRaisesRegex(RuntimeError, "Motor 3"):
                hw.enable()
        self.assertEqual(order, ["clear"])
        self.assertFalse(hw._ever_enabled)

        order.clear()
        hw2 = RealB601Hardware(make_test_cfg())
        hw2._robot = object()
        from uni_robot_agent.integrations.rebot_b601.hardware.protocol import HardwareSnapshot

        hw2.preflight_latched_faults = {"elbow_flex": {"motor_id": 3, "flags": 1, "fault": 6}}
        temps = {j: 33.0 for j in JOINTS}
        snap = HardwareSnapshot(
            physical_deg=(0.0,) * 7,
            motor_temperature_c=temps,
            can_motor_temperature_c=temps,
            temperature_max_c=33.0,
            captured_wall_s=0.0,
        )

        def ok_clear(_cfg):
            order.append("clear")
            self.assertFalse(hw2._ever_enabled)
            return {"cleared_motor_ids": [3], "verified_clean": True, "health": {}}

        def ok_enable():
            order.append("enable")
            self.assertTrue(hw2._ever_enabled)

        with (
            patch(
                "uni_robot_agent.integrations.rebot_b601.hardware.driver.clear_disabled_startup_faults",
                side_effect=ok_clear,
            ),
            patch.object(hw2, "_poll_snapshot", return_value=snap),
            patch.object(hw2, "_enable_without_zero_gate", side_effect=ok_enable),
            patch("threading.Thread"),
        ):
            hw2.enable()
        self.assertEqual(order, ["clear", "enable"])
        self.assertEqual(hw2.cleared_startup_fault_motors, [3])
        self.assertEqual(hw2.preflight_latched_faults, {})


if __name__ == "__main__":
    unittest.main()
