"""Unit and gRPC integration tests for the decoupled ReBot B601-RS RAP v3 adapter."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

import grpc

from rap.model import ActionContext, ActionFailed
from rap.protocol import rap_pb2 as pb, rap_pb2_grpc as rpc
from rap.runtime import Runtime
from rap.server import start_server

from rebot_b601_rap.adapter import RebotB601Adapter
from rebot_b601_rap.backend import B601LocalBackend
from rebot_b601_rap.constants import ARM_INSTANCE, CLOCK_ID, GRIPPER_INSTANCE, REFERENCE_FRAME, wxyz_to_xyzw, xyzw_to_wxyz
from rebot_b601_rap.hw.config import JOINTS, load_station_config
from rebot_b601_rap.hw.identity import validate_disabled_samples


def _write_temp_station_config(root: Path) -> str:
    cal_dir = root / "calibration" / "follower1"
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal = {
        joint: {"id": idx + 1, "drive_mode": 0, "homing_offset": 0, "range_min": -90, "range_max": 90}
        for idx, joint in enumerate(JOINTS)
    }
    (cal_dir / "follower1.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    cfg = {
        "robot_id": "follower1",
        "can_channel": "can0",
        "can_bitrate": 1000000,
        "usb_path": None,
        "motor_identities": {str(i): f"fake-motor-{i}" for i in range(1, 8)},
        "calibration_dir": "./calibration/follower1",
        "calibration_sha256": None,
        "lock_paths": [str(root / "rebot-b601-can0.lock")],
        "task": "Unscrew the light bulb without letting it drop and place it inside the black rectangular box.",
        "task_id": "screw-bulb",
        "policy_frame_mode": "hardware_native_zero",
        "cameras": {
            "front": {"device": "/dev/video0", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG"},
            "side": {"device": "/dev/video1", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG"},
            "extra": {
                "front_low": {"device": "/dev/video2", "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG"}
            },
            "capture_mode": "sequential",
            "sequential_warmup_frames": 3,
            "has_calibration": False,
        },
        "thermal": {"startup_max_c": 115.0, "auto_home_c": 115.0, "hard_disable_c": 125.0, "debounce_frames": 5},
        "tracking": {"soft_error_deg": 25.0, "hard_error_deg": 40.0, "max_wait_s": 10.0},
        "motion": {
            "hz": 30,
            "arm_speed_deg_s": 45.0,
            "gripper_speed_deg_s": 60.0,
            "ik_pos_tol_m": 0.002,
            "ik_rot_tol_rad": 0.02,
            "max_segment_joint_jump_rad": 0.45,
            "max_steps": 54000,
            "max_enabled_duration_s": 3600.0,
            "control_gap_timeout_s": 0.5,
            "feedback_stale_s": 0.12,
        },
    }
    cfg_path = root / "station.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(cfg_path)


class DecoupledB601AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.config_path = _write_temp_station_config(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_example_station_config_validates_if_present(self) -> None:
        import os

        env_cfg = os.environ.get("B601_STATION_EXAMPLE_CONFIG", "").strip()
        example = Path(env_cfg) if env_cfg else Path(__file__).resolve().parents[1] / "configs" / "station.example.json"
        if not example.is_file():
            self.skipTest("configs/station.example.json not colocated in overlay install tree")
        cfg = load_station_config(example)
        self.assertEqual(cfg.can_bitrate, 1_000_000)
        self.assertEqual(cfg.cameras.capture_mode, "sequential")
        self.assertEqual(cfg.lock_paths, ())

    def test_quaternion_roundtrip(self) -> None:
        wxyz = [0.70710678, 0.0, 0.70710678, 0.0]
        xyzw = wxyz_to_xyzw(wxyz)
        self.assertAlmostEqual(xyzw[3], wxyz[0], places=6)
        back = xyzw_to_wxyz(xyzw)
        for a, b in zip(wxyz, back):
            self.assertAlmostEqual(a, b, places=6)

    def test_whitelisted_residual_fault2_allowed_for_startup_clear(self) -> None:
        samples = {
            mid: {
                "mode": 0,
                "vbus": 47.5,
                "temperature_c": 28.0,
                "velocity": 0.0,
                "position_deg": 0.0,
                "flags": 0 if mid <= 3 else 2,
                "fault": 2 if mid >= 3 else 0,
                "warning": 0,
            }
            for mid in range(1, 8)
        }
        # Allowed when allow_latched=True (so pre-enable Type-4 torque-off acknowledger clears it)
        validate_disabled_samples(samples, allow_latched=True)
        # Rejected after clear if fault still persists
        with self.assertRaises(RuntimeError):
            validate_disabled_samples(samples, allow_latched=False)

    def test_probe_mode_rejects_writes_and_reads_tcp_pose(self) -> None:
        backend = B601LocalBackend.from_config_path(self.config_path, fake=True, allow_motion=False)
        try:
            adapter = RebotB601Adapter(backend, allow_motion=False)
            samples = adapter.read([
                pb.TargetRef(instance_id=ARM_INSTANCE, capability="state"),
                pb.TargetRef(instance_id=GRIPPER_INSTANCE, capability="state"),
                pb.TargetRef(instance_id="camera.front", capability="rgb"),
                pb.TargetRef(instance_id="camera.side", capability="rgb"),
                pb.TargetRef(instance_id="camera.front_low", capability="rgb"),
            ])
            self.assertEqual(len(samples), 5)
            self.assertEqual({s.clock_id for s in samples}, {CLOCK_ID})
            self.assertEqual(len({s.timestamp_unix_ns for s in samples}), 1)
            from google.protobuf.json_format import MessageToDict
            arm_d = MessageToDict(samples[0].values, preserving_proto_field_name=True)
            self.assertEqual(arm_d["tcp_reference"], REFERENCE_FRAME)
            self.assertEqual(arm_d["tcp_pose"], arm_d["end_pose"])
            for s in samples[2:]:
                self.assertEqual(s.encoding, "png")
                self.assertTrue(s.data.startswith(b"\x89PNG"))

            with self.assertRaises(ActionFailed):
                adapter.execute(
                    [{"instance_id": GRIPPER_INSTANCE, "capability": "move_joints", "action": {"positions": [0.5]}}],
                    ActionContext("test-action"),
                )
        finally:
            backend.close()

    def test_allow_motion_move_eef_and_grpc_finalize(self) -> None:
        async def _run() -> None:
            backend = B601LocalBackend.from_config_path(
                self.config_path, fake=True, allow_motion=True, operator_authorized=True
            )
            adapter = RebotB601Adapter(backend, allow_motion=True)
            runtime = Runtime(
                adapter.capabilities,
                adapter,
                adapter,
                devices=adapter.devices,
                runtime_id="b601-test",
                env=adapter,
                read_only=False,
            )
            server, port = await start_server(runtime, bind="127.0.0.1:0")
            try:
                async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as ch:
                    stub = rpc.RAPStub(ch)
                    desc = await stub.Describe(pb.DescribeRequest())
                    self.assertEqual(desc.runtime_id, "b601-test")

                    # Read initial pose
                    init_pose = None
                    async for frame in stub.Read(pb.ReadRequest(targets=[
                        pb.TargetRef(instance_id=ARM_INSTANCE, capability="state"),
                    ])):
                        from google.protobuf.json_format import MessageToDict
                        d = MessageToDict(frame.samples[0].values, preserving_proto_field_name=True)
                        init_pose = d["end_pose"]
                    self.assertIsNotNone(init_pose)

                    # Move +2cm Z in-process
                    target = list(init_pose)
                    target[2] += 0.02
                    res = adapter.execute(
                        [{"instance_id": ARM_INSTANCE, "capability": "move_eef", "action": {"target_pose": target, "gripper": 0.6}}],
                        ActionContext("test-action"),
                    )
                    self.assertEqual(res["completion"], "target_reached")
                    self.assertTrue(res["ik_success"])

                    # Verify environment.finalize is advertised & callable
                    caps = {(c.instance_id, c.capability) for c in desc.capabilities}
                    self.assertIn(("environment", "finalize"), caps)
                    ep_id = adapter.get_env_state()["episode_id"]
                    fin = adapter.finalize_episode(ep_id)
                    self.assertTrue(fin["done"])
            finally:
                await server.stop(grace=1.0)
                backend.close()

        asyncio.run(_run())



    def test_plan_only_and_finish_action_recording_contract(self) -> None:
        async def _run() -> None:
            backend = B601LocalBackend.from_config_path(
                self.config_path, fake=True, allow_motion=True, operator_authorized=True
            )
            adapter = RebotB601Adapter(backend, allow_motion=True)
            runtime = Runtime(
                adapter.capabilities,
                adapter,
                adapter,
                devices=adapter.devices,
                runtime_id="b601-contract-test",
                env=adapter,
                read_only=False,
            )
            server, port = await start_server(runtime, bind="127.0.0.1:0")
            try:
                async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as ch:
                    stub = rpc.RAPStub(ch)
                    desc = await stub.Describe(pb.DescribeRequest())
                    from google.protobuf.json_format import MessageToDict
                    desc_d = MessageToDict(desc, preserving_proto_field_name=True)
                    move_eef_cap = next(
                        c for c in desc_d["capabilities"]
                        if c["instance_id"] == ARM_INSTANCE and c["capability"] == "move_eef"
                    )
                    self.assertTrue(move_eef_cap["semantics"].get("plan_only"))
                    self.assertTrue(move_eef_cap["semantics"].get("recording", {}).get("automatic_execute_action"))

                    # Read initial pose
                    init_pose = None
                    async for frame in stub.Read(pb.ReadRequest(targets=[
                        pb.TargetRef(instance_id=ARM_INSTANCE, capability="state"),
                    ])):
                        d = MessageToDict(frame.samples[0].values, preserving_proto_field_name=True)
                        init_pose = d["end_pose"]
                    self.assertIsNotNone(init_pose)

                    # 1. plan_only reachable (must not increment executions)
                    ok_target = list(init_pose)
                    ok_target[2] += 0.02
                    p_ok = adapter.plan(
                        [{"instance_id": ARM_INSTANCE, "capability": "move_eef", "action": {"target_pose": ok_target}}]
                    )
                    self.assertTrue(p_ok["ok"])
                    self.assertEqual(adapter.executions, 0)

                    # 2. plan_only unreachable (must report ok=False cleanly, zero motion)
                    bad_target = list(init_pose)
                    bad_target[0] = 2.5  # far outside B601 reach
                    p_bad = adapter.plan(
                        [{"instance_id": ARM_INSTANCE, "capability": "move_eef", "action": {"target_pose": bad_target}}]
                    )
                    self.assertFalse(p_bad["ok"])
                    self.assertTrue(bool(p_bad["reason"]))
                    self.assertEqual(adapter.executions, 0)

                    # 3. Execute rejected planning move_eef -> must set failed_stage='prepare', executed_steps=0, and finish_action={}
                    ctx_rej = ActionContext("act-rej")
                    with self.assertRaises(ActionFailed) as cm:
                        adapter.execute(
                            [{"instance_id": ARM_INSTANCE, "capability": "move_eef", "action": {"target_pose": bad_target}}],
                            ctx_rej,
                        )
                    self.assertEqual(cm.exception.result.get("failed_stage"), "prepare")
                    self.assertEqual(cm.exception.result.get("executed_steps"), 0)
                    self.assertEqual(cm.exception.result.get("completion"), "not_executed")
                    self.assertEqual(adapter.finish_action(ctx_rej), {})

                    # 4. Execute valid move_eef -> finish_action returns saved recording with 3 JPEG keyframes
                    ctx_ok = ActionContext("act-ok")
                    res = adapter.execute(
                        [{"instance_id": ARM_INSTANCE, "capability": "move_eef", "action": {"target_pose": ok_target}}],
                        ctx_ok,
                    )
                    self.assertEqual(res["completion"], "target_reached")
                    fin = adapter.finish_action(ctx_ok)
                    rec = fin.get("recording") or {}
                    self.assertEqual(rec.get("status"), "saved")
                    self.assertEqual(len(rec.get("files", [])), 3)
                    self.assertEqual(len(rec.get("keyframes", [])), 3)
                    self.assertEqual(
                        {f["camera"] for f in rec["files"]},
                        {k["camera"] for k in rec["keyframes"]},
                    )
            finally:
                await server.stop(grace=1.0)
                backend.close()

        asyncio.run(_run())


    def test_gripper_reached_reflects_measured_vs_command(self) -> None:
        backend = B601LocalBackend.from_config_path(
            self.config_path, fake=True, allow_motion=True, operator_authorized=True
        )
        try:
            adapter = RebotB601Adapter(backend, allow_motion=True)
            # Free close reaches commanded opening -> gripper_reached=True
            res_free = adapter.execute(
                [{"instance_id": GRIPPER_INSTANCE, "capability": "move_joints", "action": {"positions": [0.40]}}],
                ActionContext("grip-free"),
            )
            fb_free = res_free["feedback"][ARM_INSTANCE]
            self.assertTrue(fb_free["gripper_reached"])
            self.assertAlmostEqual(fb_free["measured"]["gripper_command"], 0.40, places=3)

            # Simulate object blocking fingers at 0.50 while commanding 0.39 -> gripper_reached=False
            orig_step = backend.step
            def blocked_step(command, *, expected_state_version=None, capture_observation=True):
                reply = orig_step(command, expected_state_version=expected_state_version, capture_observation=capture_observation)
                reply["snapshot"]["state"]["arms"]["follower"]["gripper"] = 0.50
                reply["snapshot"]["state"]["arms"]["follower"]["gripper_command"] = 0.39
                return reply
            backend.step = blocked_step
            res_blk = adapter.execute(
                [{"instance_id": GRIPPER_INSTANCE, "capability": "move_joints", "action": {"positions": [0.39]}}],
                ActionContext("grip-blocked"),
            )
            fb_blk = res_blk["feedback"][ARM_INSTANCE]
            self.assertFalse(fb_blk["gripper_reached"])
            self.assertAlmostEqual(fb_blk["measured"]["gripper"], 0.50, places=3)
            self.assertAlmostEqual(fb_blk["measured"]["gripper_command"], 0.39, places=3)
            self.assertAlmostEqual(fb_blk["measured"]["gripper_error"], 0.11, places=3)
        finally:
            backend.close()


    def test_bundled_native_homing_full_sequence(self) -> None:
        import logging
        from types import SimpleNamespace
        import numpy as np
        from rebot_b601_rap.hw.homing.startup_home import home_before_policy
        from rebot_b601_rap.hw.homing.home_geometry import B601HomeGeometry
        from rebot_b601_rap.hw.homing.native_homing import JOINTS

        geom = B601HomeGeometry()
        dirs = dict(zip(JOINTS, [float(v) for v in geom.scale]))
        lims = {
            JOINTS[i]: tuple(geom.config["driver_motor_limits_deg"][i])
            for i in range(6)
        }
        lims["gripper"] = (-10.0, 270.0)

        class _StubRobot:
            def __init__(self) -> None:
                self.config = SimpleNamespace(joint_directions=dirs, joint_limits=lims)
                # Start from a realistic working pose + open gripper
                self.phys = np.array([20.0, 75.0, 85.0, -50.0, 5.0, 30.0, 90.0], dtype=float)
                self.safe_zero_called = False
                self.send_count = 0

            def send_action(self, action: dict[str, float]) -> dict[str, float]:
                self.send_count += 1
                sent = {}
                for idx, j in enumerate(JOINTS):
                    raw = float(action[f"{j}.pos"])
                    phys = raw * dirs[j]
                    self.phys[idx] = phys
                    sent[f"{j}.pos"] = phys
                return sent

            def safe_zero(self, *, exit_on_complete: bool = False) -> None:
                self.safe_zero_called = True
                self.phys[:6] = 0.0
                logging.getLogger("lerobot_robot_seeed_b601.seeed_b601_follower").info("safe_zero done.")

        class _StubMonitor:
            error = None
            permanent_error = None
            fault_kind = None
            shutdown_only = False
            _shutdown_home_authorized = False

            def __init__(self, robot: _StubRobot) -> None:
                self.robot = robot

            def snapshot(self):
                return self.robot.phys.copy(), {"feedback_age_max": 0.0, "temperature_max": 32.0}

            def refresh_disabled(self):
                return self.snapshot()

        robot = _StubRobot()
        monitor = _StubMonitor(robot)
        events = []
        result = {}
        measured = home_before_policy(
            robot,
            monitor,
            lambda kind, **kw: events.append(kind),
            result,
            gripper_speed_deg_s=180.0,
            phase="shutdown",
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["zero_verified"])
        self.assertTrue(result["driver_completed"])
        self.assertTrue(robot.safe_zero_called)
        self.assertEqual(result["method"], "forward_checked_home_then_native_finish")
        self.assertLessEqual(float(np.max(np.abs(measured))), 0.1)

    def test_stop_return_home_and_arm_state_alignment(self) -> None:
        backend = B601LocalBackend.from_config_path(
            self.config_path, fake=True, allow_motion=True, operator_authorized=True
        )
        try:
            adapter = RebotB601Adapter(backend, allow_motion=True)
            adapter.stop("test_stop")
            self.assertEqual(adapter.stops, 1)

            samples = adapter.read([pb.TargetRef(instance_id=ARM_INSTANCE, capability="state")])
            from google.protobuf.json_format import MessageToDict
            arm_d = MessageToDict(samples[0].values, preserving_proto_field_name=True)
            self.assertIn("temperature_max_c", arm_d)
            self.assertEqual(arm_d["gripper_native_unit"], "deg")

            res = adapter.execute(
                [{"instance_id": ARM_INSTANCE, "capability": "return_home", "action": {"gripper_completion": "hold"}}],
                ActionContext("home-1"),
            )
            self.assertEqual(res["completion"], "target_reached")
            self.assertEqual(res["feedback"][ARM_INSTANCE]["diagnostics"]["method"], "forward_checked_safe_home")

            # preview_joints via adapter.plan([move_joints]) must handle tuple limits_deg
            p_joint = adapter.plan(
                [{"instance_id": ARM_INSTANCE, "capability": "move_joints", "action": {"positions": [0.0, 0.2, 0.4, 0.0, 0.0, 0.0], "gripper": 0.3}}]
            )
            self.assertTrue(p_joint["ok"])
            p_bad_grip = adapter.plan(
                [{"instance_id": ARM_INSTANCE, "capability": "move_joints", "action": {"positions": [0.0] * 6, "gripper": 1.5}}]
            )
            self.assertFalse(p_bad_grip["ok"])
            self.assertIn("out of range", p_bad_grip["reason"])
            p_backend_bad_grip = backend.preview_joints([0.0] * 6, 1.5)
            self.assertFalse(p_backend_bad_grip["ok"])
            self.assertEqual(p_backend_bad_grip["reason"], "gripper_out_of_limits")

            # return_home(gripper_completion="hold") must preserve clamped gripper instead of releasing
            adapter.execute(
                [{"instance_id": GRIPPER_INSTANCE, "capability": "move_joints", "action": {"positions": [0.08]}}],
                ActionContext("clamp-1"),
            )
            held_before = backend.hardware.read_state().physical_deg[6]
            adapter.execute(
                [{"instance_id": ARM_INSTANCE, "capability": "return_home", "action": {"gripper_completion": "hold"}}],
                ActionContext("home-hold"),
            )
            self.assertAlmostEqual(backend.hardware.read_state().physical_deg[6], held_before, places=3)

            # return_home(gripper_completion="close") must close gripper to 0 deg
            adapter.execute(
                [{"instance_id": GRIPPER_INSTANCE, "capability": "move_joints", "action": {"positions": [0.50]}}],
                ActionContext("open-1"),
            )
            adapter.execute(
                [{"instance_id": ARM_INSTANCE, "capability": "return_home", "action": {"gripper_completion": "close"}}],
                ActionContext("home-close"),
            )
            self.assertAlmostEqual(backend.hardware.read_state().physical_deg[6], 0.0, places=3)
        finally:
            backend.close()

    def test_homing_deadline_runs_on_worker_thread(self) -> None:
        import threading
        from rebot_b601_rap.hw.homing.native_homing import HomingTimeout, _check_cooperative_deadline, homing_deadline
        from rebot_b601_rap.hw.safety import homing_deadline as safety_deadline

        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                with safety_deadline(1.0):
                    pass
                with homing_deadline(1.0):
                    _check_cooperative_deadline()
                with homing_deadline(-0.1):
                    _check_cooperative_deadline()
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=2.0)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], HomingTimeout)

    def test_residual_fault2_clears_without_crash(self) -> None:
        from rebot_b601_rap.hw.identity import clear_disabled_startup_faults

        cfg = load_station_config(self.config_path)

        class _FakeProbe:
            def __init__(self, _ch: str) -> None:
                self.cleared = False
                self.ack_ids: list[int] = []

            def sample(self, *, stale_s: float = 0.5):
                return {
                    mid: {
                        "mode": 0,
                        "vbus": 48.0,
                        "temperature_c": 28.0,
                        "velocity": 0.0,
                        "position_deg": 0.0,
                        "flags": 0,
                        "fault": 2 if (mid == 3 and not self.cleared) else 0,
                        "warning": 0,
                    }
                    for mid in range(1, 8)
                }

            def acknowledge(self, mid: int) -> None:
                self.ack_ids.append(mid)
                self.cleared = True

            def close(self) -> None:
                return None

        res = clear_disabled_startup_faults(
            cfg,
            telemetry_factory=_FakeProbe,
            stable_window_s=0.01,
            clear_timeout_s=0.2,
            post_verify_s=0.01,
        )
        self.assertEqual(res["cleared_motor_ids"], [3])
        self.assertTrue(res["verified_clean"])

    def test_front_home_failure_and_gripper_stall_fail_closed(self) -> None:
        import logging
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from rebot_b601_rap.hw.homing.front_home import plan_home
        from rebot_b601_rap.hw.homing.home_geometry import B601HomeGeometry
        from rebot_b601_rap.hw.homing.native_homing import HardwareError, JOINTS
        from rebot_b601_rap.hw.homing.startup_home import home_before_policy

        geom = B601HomeGeometry()
        with self.assertRaises(HardwareError):
            plan_home(geom, np.array([15.0, 0, 0, 0, 0, 0, 0], dtype=float), [(-10, 10)] * 6 + [(0, 270)])

        dirs = dict(zip(JOINTS, [float(v) for v in geom.scale]))
        lims = {JOINTS[i]: tuple(geom.config["driver_motor_limits_deg"][i]) for i in range(6)}
        lims["gripper"] = (-10.0, 270.0)
        robot = SimpleNamespace(
            config=SimpleNamespace(joint_directions=dirs, joint_limits=lims),
            send_action=lambda action: {j + ".pos": float(action[j + ".pos"]) * dirs[j] for j in JOINTS},
            safe_zero=lambda exit_on_complete=False: logging.getLogger("lerobot_robot_seeed_b601.seeed_b601_follower").info("safe_zero done."),
        )
        stalled_phys = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8.0], dtype=float)
        monitor = SimpleNamespace(
            error=None,
            permanent_error=None,
            fault_kind=None,
            shutdown_only=False,
            _shutdown_home_authorized=False,
            snapshot=lambda: (stalled_phys.copy(), {"feedback_age_max": 0.0, "temperature_max": 30.0}),
            refresh_disabled=lambda: (stalled_phys.copy(), {"feedback_age_max": 0.0, "temperature_max": 30.0}),
        )
        clock = [0.0]

        def _fake_sleep(dt: float) -> None:
            clock[0] += max(float(dt), 0.1)

        result = {}
        with patch("rebot_b601_rap.hw.homing.native_homing.time.monotonic", side_effect=lambda: clock[0]), \
             patch("rebot_b601_rap.hw.homing.native_homing.time.sleep", side_effect=_fake_sleep), \
             patch("rebot_b601_rap.hw.homing.zero_servo.time.monotonic", side_effect=lambda: clock[0]):
            with self.assertRaises(HardwareError):
                home_before_policy(robot, monitor, lambda *_a, **_k: None, result, phase="shutdown")
        self.assertTrue(getattr(robot, "_native_home_inhibited", False))
        self.assertFalse(result["ok"])

    def test_server_watchdog_shuts_down_on_hardware_fault(self) -> None:
        from unittest.mock import patch
        from rebot_b601_rap import server as srv_mod

        seen: list[str] = []

        async def _run() -> None:
            runtime, adapter = srv_mod.build_runtime(
                config_path=self.config_path, fake=True, allow_motion=True, operator_authorized=True
            )
            orig_close = adapter.transport.close

            def _tracked_close(reason: str = "shutdown"):
                seen.append(reason)
                return orig_close(reason)

            adapter.transport.close = _tracked_close
            adapter.transport.hardware.inject_fault("watchdog_test_fault")
            args = SimpleNamespace(
                config=self.config_path,
                bind="localhost:0",
                runtime_id="b601-watchdog-test",
                fake=True,
                allow_motion=True,
                operator_authorized=True,
            )
            with patch.object(srv_mod, "build_runtime", return_value=(runtime, adapter)):
                await asyncio.wait_for(srv_mod.serve(args), timeout=5.0)

        from types import SimpleNamespace
        asyncio.run(_run())
        self.assertEqual(seen, ["watchdog_test_fault"])

if __name__ == "__main__":
    unittest.main()
