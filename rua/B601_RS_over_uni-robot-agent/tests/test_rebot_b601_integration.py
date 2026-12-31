"""End-to-end offline integration test via loopback EnvironmentService and GripperTools."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.integrations.rebot_b601 import get_integration_spec
from uni_robot_agent.integrations.rebot_b601.config import (
    CameraSpec,
    CamerasConfig,
    StationConfig,
)
from uni_robot_agent.context.prompt import PromptContext
from uni_robot_agent.integrations.rebot_b601 import prompt as b601_prompt
from uni_robot_agent.integrations.rebot_b601.environment.adapter import RebotB601Adapter
from uni_robot_agent.integrations.rebot_b601.hardware.fake import FakeB601Hardware
from uni_robot_agent.integrations.rebot_b601.kinematics import (
    B601Kinematics,
    physical_deg_to_urdf_rad,
    rot_to_rpy_xyz,
    rotation_exp,
)
from uni_robot_agent.integrations.rebot_b601.session import validate_episode
from uni_robot_agent.services.environment.client import EnvironmentClient
from uni_robot_agent.services.environment.contracts import (
    CaptureRequest,
    EpisodeInfo,
    FinishRequest,
    NativeCommand,
    RequestRejected,
    StepRequest,
)
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.hosting import HttpServer, create_app
from uni_robot_agent.tools.clean import result_view
from uni_robot_agent.tools.gripper.contracts import GripperRequest, HoldRequest, MoveRequest
from uni_robot_agent.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor


def make_cfg() -> StationConfig:
    return StationConfig(
        robot_id="follower1",
        motor_identities={str(i): f"000000000000000{i}" for i in range(1, 8)},
        calibration_dir=str(Path(tempfile.gettempdir()) / "fake_cal"),
        cameras=CamerasConfig(
            front=CameraSpec(device="/dev/null"),
            side=CameraSpec(device="/dev/null"),
        ),
    )


class RebotB601IntegrationTest(unittest.TestCase):
    def test_spec_profiles_and_session_validation(self) -> None:
        spec = get_integration_spec()
        self.assertEqual(spec.name, "rebot_b601")
        self.assertEqual(set(spec.tool_profiles), {"direct", "clean", "readonly", "hybrid", "clean_hybrid"})
        self.assertEqual(spec.execution_mode, "replanning")
        self.assertFalse(spec.allow_automatic_retry)

        readonly_session = SimpleNamespace(
            context=SimpleNamespace(args=SimpleNamespace(robot_id="follower1", tool_profile="readonly")),
            episode=SimpleNamespace(
                description=SimpleNamespace(
                    integration="rebot_b601",
                    environment=SimpleNamespace(metadata={"robot_id": "follower1", "motion_enabled": False}),
                )
            ),
        )
        validate_episode(readonly_session)

        direct_on_readonly = SimpleNamespace(
            context=SimpleNamespace(args=SimpleNamespace(robot_id="follower1", tool_profile="direct")),
            episode=readonly_session.episode,
        )
        with self.assertRaises(ValueError):
            validate_episode(direct_on_readonly)

    def test_loopback_http_wholepath_and_finish(self) -> None:
        cfg = make_cfg()
        kin = B601Kinematics(tcp=cfg.tcp, limits_deg=cfg.limits_deg)
        hw = FakeB601Hardware(cfg)
        hw.open_observation()
        hw.enable()
        adapter = RebotB601Adapter(hw, cfg, episode_id="ep-test-001", motion=True)

        with tempfile.TemporaryDirectory() as tmp:
            artifacts = ArtifactStore(Path(tmp) / "env")
            info = EpisodeInfo(
                episode_id="ep-test-001",
                integration="rebot_b601",
                task=cfg.task,
                environment=adapter.description,
                capabilities=["published_observations", "native"],
                metadata={
                    "task_id": cfg.task_id,
                    "robot_id": cfg.robot_id,
                    "physical_hardware": False,
                    "fake": True,
                    "motion_enabled": True,
                },
            )
            service = EnvironmentService(adapter, info, artifacts)
            service.initialize()
            server = HttpServer(create_app(build_router(service)), "127.0.0.1", 0)
            server.start_background()
            client = EnvironmentClient(server.url)
            try:
                connected = client.connect()
                self.assertEqual(connected.integration, "rebot_b601")
                self.assertEqual(connected.environment.metadata["normalized_opening_tolerance"], 0.03)
                jk_joints = connected.environment.metadata["joint_kinematics"]["follower"]["joints"]
                self.assertEqual(len(jk_joints), 6)
                self.assertEqual(jk_joints[5]["name"], "wrist_roll")
                self.assertEqual(len(jk_joints[5]["command_limits_rad"]), 2)

                snap = client.capture(CaptureRequest(high_resolution=False))
                self.assertEqual(set(snap["cameras"]), {"front", "side"})
                init_meta = snap["state"]["arms"]["follower"]["metadata"]
                self.assertTrue(init_meta.get("gripper_opening_measured"))
                self.assertEqual(len(init_meta.get("physical_motor_deg", [])), 7)

                # Move into a comfortable workspace pose via NativeCommand (Phase 2 compatibility).
                raw_mid = [0.0, 50.0, -95.0, -20.0, 0.0, 0.0, 120.0 / 6.0]
                res_native = client.step(
                    StepRequest(command=NativeCommand(values=raw_mid), expected_state_version=0)
                )
                self.assertEqual(res_native.execution_status, "completed")
                self.assertGreater(res_native.state_after.native_steps, 0)

                # Exercise wholepath MotionExecutor.move() for an in-place wrist rotation.
                q_mid = physical_deg_to_urdf_rad([0.0, 50.0, 95.0, 20.0, 0.0, 0.0])
                t_mid = kin.fk(q_mid)
                t_rot = t_mid.copy()
                axis_world = t_mid[:3, :3] @ np.array([1.0, 0.0, 0.0])
                t_rot[:3, :3] = rotation_exp(math.radians(30.0) * axis_world) @ t_mid[:3, :3]
                rpy = rot_to_rpy_xyz(t_rot[:3, :3])
                pose6 = [*t_rot[:3, 3].tolist(), *rpy]

                executor = MotionExecutor(ClientPrimitiveBackend(client))
                move_res = executor.move(
                    MoveRequest(
                        targets=[{"arm": "follower", "pose": pose6, "gripper": 0.45}],
                        max_steps=8,
                    )
                )
                self.assertEqual(move_res["execution"], "wholepath")
                self.assertEqual(move_res["stop_reason"], "targets_reached", f"Unexpected stop: {move_res}")
                self.assertTrue(move_res["pose_reached"])
                self.assertTrue(move_res["targets_reached"])
                self.assertTrue(move_res["arms"]["follower"]["opening_reached"])
                self.assertEqual(move_res["arms"]["follower"]["opening_status"], "reached")

                # Simulated blocked gripper closure reports not_reached; torque stays in hardware layer.
                hw.inject_gripper_contact(145.0, torque_nm=-1.8)
                blocked_res = executor.move(
                    MoveRequest(
                        targets=[{"arm": "follower", "pose": pose6, "gripper": 0.0}],
                        max_steps=8,
                    )
                )
                self.assertTrue(blocked_res["pose_reached"])
                self.assertFalse(blocked_res["targets_reached"])
                blocked_arm = blocked_res["arms"]["follower"]
                self.assertFalse(blocked_arm["opening_reached"])
                self.assertEqual(blocked_arm["opening_status"], "not_reached")
                self.assertGreater(blocked_arm["opening_error"], 0.4)
                self.assertEqual(hw.read_state().motor_torque_nm["gripper"], -1.8)
                blocked_snap = client.capture(CaptureRequest(high_resolution=False))
                cleaned = result_view({"state": blocked_snap["state"], "feedback": blocked_res})
                self.assertFalse(cleaned["feedback"]["arms"]["follower"]["opening_reached"])
                self.assertEqual(cleaned["feedback"]["arms"]["follower"]["opening_status"], "not_reached")
                clean_meta = cleaned["state"]["arms"]["follower"]["metadata"]
                self.assertTrue(clean_meta.get("gripper_opening_measured"))
                self.assertEqual(len(clean_meta.get("physical_motor_deg", [])), 7)
                self.assertNotIn("gripper_torque_nm", cleaned["state"]["arms"]["follower"]["metadata"])
                self.assertNotIn("motor_temperature_c", cleaned["state"]["arms"]["follower"]["metadata"])
                hw.inject_gripper_contact(None, torque_nm=0.0)

                # Stationary release via MotionExecutor.gripper() and pure hold via HoldRequest.
                rel_res = executor.gripper(
                    GripperRequest(arms=["follower"], action="release", openings={"follower": 0.8}, steps=3)
                )
                self.assertEqual(rel_res["execution"], "wholepath_joint_hold")
                self.assertEqual(rel_res["action"], "release")
                self.assertAlmostEqual(rel_res["arms"]["follower"]["actual_gripper"], 0.8, places=2)

                hold_res = executor.hold(HoldRequest(steps=2))
                self.assertEqual(hold_res["execution"], "wholepath_joint_hold")
                self.assertEqual(hold_res["action"], "hold")

                # Reject unreachable pose gracefully without ending episode.
                bad_res = executor.move(
                    MoveRequest(
                        targets=[{"arm": "follower", "pose": [2.0, 0.0, 0.3, 0.0, 0.0, 0.0]}],
                        max_steps=4,
                    )
                )
                self.assertEqual(bad_res["stop_reason"], "planning_rejected")
                snap_after_bad = client.capture(CaptureRequest(high_resolution=False))
                self.assertFalse(snap_after_bad["state"]["ended"])

                # Finish cleanly and verify external assessment + mode=0 confirmed_idle.
                finish_res = client.finish(FinishRequest(reason="test_done", status="success"))
                outcome = finish_res["outcome"]
                self.assertIsNone(outcome["task_success"])
                self.assertEqual(outcome["stop"]["status"], "confirmed_idle")
                self.assertEqual(outcome["stop"]["homing"], "completed")
                self.assertEqual(outcome["stop"]["disable"], "verified_mode0")
            finally:
                client.close()
                server.stop(timeout_s=5)
                service.close()
                artifacts.close()


    def test_multi_camera_config_capture_and_prompt(self) -> None:
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            CamerasConfig(
                front=CameraSpec(device="/dev/null"),
                side=CameraSpec(device="/dev/null"),
                extra={"front": CameraSpec(device="/dev/null")},
            )
        with self.assertRaises(ValidationError):
            CamerasConfig(
                front=CameraSpec(device="/dev/null"),
                side=CameraSpec(device="/dev/null"),
                extra={"side": CameraSpec(device="/dev/null")},
            )
        with self.assertRaises(ValidationError):
            CamerasConfig(
                front=CameraSpec(device="/dev/null"),
                side=CameraSpec(device="/dev/null"),
                extra={" ": CameraSpec(device="/dev/null")},
            )

        cfg3 = StationConfig(
            robot_id="follower1",
            motor_identities={str(i): f"000000000000000{i}" for i in range(1, 8)},
            calibration_dir=str(Path(tempfile.gettempdir()) / "fake_cal"),
            cameras=CamerasConfig(
                front=CameraSpec(device="/dev/null"),
                side=CameraSpec(device="/dev/null"),
                extra={"front_low": CameraSpec(device="/dev/null")},
            ),
        )
        hw3 = FakeB601Hardware(cfg3)
        adapter3 = RebotB601Adapter(hw3, cfg3, episode_id="ep-cam3", motion=False)
        self.assertEqual(
            [(c.name, c.role) for c in adapter3.description.cameras],
            [("front", "scene"), ("front_low", "scene"), ("side", "wrist")],
        )

        obs_all = adapter3.capture()
        self.assertEqual(list(obs_all.cameras), ["front", "front_low", "side"])
        obs_one = adapter3.capture(["front_low"])
        self.assertEqual(list(obs_one.cameras), ["front_low"])
        with self.assertRaises(RequestRejected):
            adapter3.capture(["front_low", "front_low"])
        with self.assertRaises(RequestRejected):
            adapter3.capture(["missing"])
        with self.assertRaises(RequestRejected):
            adapter3.capture([])

        def make_episode(desc):
            return SimpleNamespace(
                instruction="Unscrew the light bulb",
                description=SimpleNamespace(environment=desc),
                state=SimpleNamespace(model_dump_json=lambda: "{}"),
            )

        p3 = b601_prompt.build(
            PromptContext(
                integration_name="rebot_b601",
                tool_profile="clean",
                episode=make_episode(adapter3.description),
                task="Unscrew the light bulb",
            )
        )
        self.assertIn("'front_low'", p3.system)
        self.assertIn("image up is +Z", p3.system)
        self.assertIn("0.0=closed (full closure with native preload)", p3.system)
        self.assertIn("blocks the fingers", p3.system)
        for forbidden in ("motor_temperature_c", "motor_torque_nm", "gripper_torque_nm", "physical_motor_deg"):
            self.assertNotIn(forbidden, p3.system)

        cfg2 = make_cfg()
        hw2 = FakeB601Hardware(cfg2)
        adapter2 = RebotB601Adapter(hw2, cfg2, episode_id="ep-cam2", motion=False)
        p2 = b601_prompt.build(
            PromptContext(
                integration_name="rebot_b601",
                tool_profile="clean",
                episode=make_episode(adapter2.description),
                task="Unscrew the light bulb",
            )
        )
        self.assertNotIn("'front_low'", p2.system)
        self.assertIn("'front'", p2.system)
        self.assertIn("'side'", p2.system)


    def test_sequential_camera_capture_never_overlaps_streams(self) -> None:
        import sys
        from unittest.mock import patch

        from uni_robot_agent.integrations.rebot_b601.hardware.cameras import DualUSBCameras

        cfg = CamerasConfig(
            front=CameraSpec(device="/dev/fake-front"),
            side=CameraSpec(device="/dev/fake-side"),
            extra={"front_low": CameraSpec(device="/dev/fake-low")},
            capture_mode="sequential",
            sequential_warmup_frames=3,
        )
        active = 0
        max_concurrent = 0
        opened_devices: list[str] = []

        class _FakeCap:
            def __init__(self, device: str, _backend: int) -> None:
                nonlocal active, max_concurrent
                self._open = True
                self.device = device
                opened_devices.append(device)
                active += 1
                max_concurrent = max(max_concurrent, active)

            def isOpened(self) -> bool:
                return self._open

            def set(self, _prop: int, _val: float) -> bool:
                return True

            def read(self):
                return True, np.full((480, 640, 3), 120, dtype=np.uint8)

            def release(self) -> None:
                nonlocal active
                if self._open:
                    self._open = False
                    active -= 1

        fake_cv2 = SimpleNamespace(
            CAP_V4L2=200,
            CAP_PROP_FOURCC=6,
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            CAP_PROP_FPS=5,
            CAP_PROP_BUFFERSIZE=38,
            INTER_AREA=3,
            COLOR_BGR2RGB=4,
            VideoWriter_fourcc=lambda *_args: 1196444237,
            VideoCapture=_FakeCap,
            cvtColor=lambda img, _code: img[:, :, ::-1],
            resize=lambda img, size, interpolation=None: img,
        )

        cams = DualUSBCameras(cfg)
        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            cams.open()
            self.assertEqual(active, 0)
            self.assertEqual(max_concurrent, 1)
            frames = cams.capture()
            self.assertEqual(list(frames), ["front", "front_low", "side"])
            self.assertEqual(active, 0)
            self.assertEqual(max_concurrent, 1)
            for frame in frames.values():
                self.assertEqual(frame.shape, (480, 640, 3))
            cams.close()
        self.assertEqual(len(opened_devices), 6)


if __name__ == "__main__":
    unittest.main()
