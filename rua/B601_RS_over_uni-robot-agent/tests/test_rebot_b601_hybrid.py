"""End-to-end offline tests for model-agnostic ReBot B601-RS hybrid integration."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import uvicorn

from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.integrations.rebot_b601 import get_integration_spec
from uni_robot_agent.integrations.rebot_b601.action_binding import (
    BINDING_NAME,
    b601_joint_profile,
    create_binding,
)
from uni_robot_agent.integrations.rebot_b601.config import StationConfig
from uni_robot_agent.integrations.rebot_b601.environment.adapter import RebotB601Adapter
from uni_robot_agent.integrations.rebot_b601.hardware.fake import FakeB601Hardware
from uni_robot_agent.integrations.rebot_b601.kinematics import urdf_rad_to_physical_deg
from uni_robot_agent.integrations.prepared_episode import Episode
from uni_robot_agent.services.actor.client import ActorClient
from uni_robot_agent.services.actor.contracts import (
    ActorInfo,
    NumericChunk,
)
from uni_robot_agent.services.actor.routes import build_router as build_actor_router
from uni_robot_agent.services.actor.service import ActorService
from uni_robot_agent.services.environment.client import EnvironmentClient, EnvironmentRequestError
from uni_robot_agent.services.environment.contracts import (
    EpisodeInfo,
    JointCommand,
    JointTarget,
    RequestRejected,
    StepRequest,
)
from uni_robot_agent.services.environment.routes import build_router as build_env_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.hosting import create_app
from uni_robot_agent.tools.gripper.provider import GripperTools
from uni_robot_agent.tools.hybrid.provider import HybridTools
from uni_robot_agent.tools.hybrid.reviewer import ChunkReviewer

import threading
import time


def _station_config() -> StationConfig:
    return StationConfig.model_validate(
        {
            "robot_id": "follower1",
            "can_channel": "can0",
            "motor_identities": {str(i): f"uid-{i}" for i in range(1, 8)},
            "calibration_dir": str(Path(tempfile.gettempdir()) / "fake_cal"),
            "cameras": {
                "front": {"device": "/dev/null", "width": 64, "height": 48, "fps": 30},
                "side": {"device": "/dev/null", "width": 64, "height": 48, "fps": 30},
                "extra": {
                    "front_low": {"device": "/dev/null", "width": 64, "height": 48, "fps": 30},
                },
            },
        }
    )


class _BackgroundUvicorn:
    def __init__(self, app) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.port = 0

    def __enter__(self) -> str:
        self.thread.start()
        deadline = time.monotonic() + 10.0
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            raise RuntimeError("Test HTTP server failed to start")
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *_args) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


class _FakePolicyBackend:
    def __init__(self, model_name: str, actions: list[list[float]], *, horizon: int = 8) -> None:
        self.actions = actions
        self.profile = b601_joint_profile(["front", "side"], horizon=horizon, frequency_hz=30.0)
        self.info = ActorInfo(
            model=model_name,
            runtime="fake_runtime",
            model_id="1" * 64,
            checkpoint_sha256="2" * 64,
            model_config_name=f"cfg_{model_name}",
            profile=self.profile,
            policy_rng_seed=0,
        )
        self.last_observation = None
        self._active = None

    def create_session(self):
        self._active = object()
        return self._active

    def close_session(self, state):
        if state is self._active:
            self._active = None

    def predict_batch(self, requests):
        self.last_observation = requests[0].observation
        return [NumericChunk(actions=self.actions)]

    def close(self):
        self._active = None


class _CountingFakeHardware(FakeB601Hardware):
    def __init__(self, cfg: StationConfig, **kwargs) -> None:
        super().__init__(cfg, **kwargs)
        self.observe_calls = 0

    def observe(self, cameras=None):
        self.observe_calls += 1
        return super().observe(cameras)


class RebotB601HybridTest(unittest.TestCase):
    def test_preview_joints_and_limits(self) -> None:
        cfg = _station_config()
        hw = FakeB601Hardware(cfg, initial_deg=(0.0, 20.0, 20.0, -10.0, 0.0, 0.0, 100.0))
        hw.open_observation()
        hw.enable()
        adapter = RebotB601Adapter(hw, cfg, episode_id="ep-prev", motion=True)
        try:
            self.assertTrue(adapter.description.arms[0].control.joint_preview)
            self.assertEqual(adapter.description.action_binding, BINDING_NAME)
            q_ok = np.deg2rad([5.0, 25.0, 20.0, -10.0, 0.0, 10.0]).tolist()
            preview = adapter.preview_joints([JointCommand(arms={"follower": JointTarget(joints=q_ok, gripper=0.5)})])
            self.assertEqual(len(preview["trajectory"]), 1)
            self.assertIn("follower", preview["trajectory"][0])
            self.assertIn("gripper_applied_opening", preview["trajectory"][0]["follower"])
            self.assertIn("requested_trajectory", preview)

            q_bad = np.deg2rad([200.0, 25.0, 20.0, -10.0, 0.0, 10.0]).tolist()
            with self.assertRaises(RequestRejected):
                adapter.preview_joints([JointCommand(arms={"follower": JointTarget(joints=q_bad, gripper=0.5)})])
        finally:
            hw.close()

    def test_binding_model_agnostic_and_safety_rules(self) -> None:
        cfg = _station_config()
        hw = FakeB601Hardware(cfg, initial_deg=(0.0, 10.0, 10.0, -10.0, 0.0, 0.0, 0.0))
        hw.open_observation()
        hw.enable()
        hw.position = np.array([0.0, 10.0, 10.0, -10.0, 0.0, 0.0, -0.5], dtype=np.float64)
        adapter = RebotB601Adapter(hw, cfg, episode_id="ep-bind", motion=True)
        try:
            info = EpisodeInfo(
                episode_id="ep-bind",
                integration="rebot_b601",
                task="test",
                environment=adapter.description,
                capabilities=["published_observations", "native", "deferred_step_observation"],
                metadata={"motion_enabled": True, "robot_id": "follower1"},
            )
            state = adapter.read_state().model_dump(mode="json")
            self.assertAlmostEqual(state["arms"]["follower"]["metadata"]["physical_motor_deg"][6], -0.5, places=3)

            # Admits any compatible model name (wall_oss_05, pi05, etc.).
            for model_name in ("wall_oss_05", "pi05"):
                backend = _FakePolicyBackend(model_name, [[0.0] * 7 for _ in range(4)], horizon=4)
                binding = create_binding(BINDING_NAME, None, info, backend.info)
                manifest = {"state_version": 0, "state": state, "cameras": {}}
                # Arm scaling: recorded [1, 1, -1, -1, -1, 1, 6]. Gripper 56.2 -> 337.2 deg -> clipped to 270 -> 1.0
                actions = [[1.0, 10.0, -12.0, 15.0, -2.0, 3.0, 56.2] for _ in range(4)]
                proposal = binding.decode_prediction(
                    NumericChunk(actions=actions), manifest, {}, {"active_groups": ["follower"], "openings": {}, "opening_requests": {}}
                )
                self.assertEqual(proposal.metadata["gripper_clipped_samples"], 4)
                self.assertAlmostEqual(proposal.rows[0]["follower"]["gripper_opening"], 1.0, places=6)
                arm_phys = urdf_rad_to_physical_deg(proposal.rows[0]["follower"]["joints"])
                np.testing.assert_allclose(arm_phys, [1.0, 10.0, 12.0, -15.0, 2.0, 3.0], atol=1e-5)

                # Fail-closed rejection when any arm joint exceeds safe physical limits.
                bad_actions = [[160.0, 10.0, -12.0, 15.0, -2.0, 3.0, 20.0] for _ in range(4)]
                with self.assertRaises(ValueError):
                    binding.decode_prediction(
                        NumericChunk(actions=bad_actions),
                        manifest,
                        {},
                        {"active_groups": ["follower"], "openings": {}, "opening_requests": {}},
                    )
        finally:
            hw.close()

    def test_deferred_step_observation_gate_when_capability_absent(self) -> None:
        cfg = _station_config()
        hw = FakeB601Hardware(cfg)
        hw.open_observation()
        hw.enable()
        adapter = RebotB601Adapter(hw, cfg, episode_id="ep-nodefer", motion=True)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = ArtifactStore(Path(tmp) / "env")
            info = EpisodeInfo(
                episode_id="ep-nodefer",
                integration="rebot_b601",
                task="test",
                environment=adapter.description,
                capabilities=["published_observations", "native"],  # deliberately missing deferred_step_observation
                metadata={"motion_enabled": True, "robot_id": "follower1"},
            )
            service = EnvironmentService(adapter, info, artifacts)
            service.initialize()
            try:
                with _BackgroundUvicorn(create_app(build_env_router(service))) as env_url:
                    client = EnvironmentClient(env_url)
                    client.connect()
                    with self.assertRaises(EnvironmentRequestError):
                        client.step(
                            StepRequest(
                                command=JointCommand(arms={"follower": JointTarget(joints=[0.0] * 6, gripper=0.5)}),
                                expected_state_version=0,
                                capture_observation=False,
                            )
                        )
                    self.assertEqual(adapter.steps, 0)
                    client.close()
            finally:
                service.close()
                artifacts.close()

    def test_end_to_end_http_actor_act_deferred_capture_and_reviewer(self) -> None:
        cfg = _station_config()
        hw = _CountingFakeHardware(cfg, initial_deg=(0.0, 20.0, 20.0, -10.0, 0.0, 0.0, 120.0))
        hw.open_observation()
        hw.enable()
        adapter = RebotB601Adapter(hw, cfg, episode_id="ep-e2e", motion=True)
        chunk_actions = [[0.0, 20.0 + i * 0.5, -20.0, 10.0, 0.0, float(i), 25.0] for i in range(6)]
        actor_backend = _FakePolicyBackend("wall_oss_05", chunk_actions, horizon=6)
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp) / "session"
            session_dir.mkdir(parents=True, exist_ok=True)
            env_store = ArtifactStore(Path(tmp) / "env")
            agent_store = ArtifactStore(session_dir / "artifacts")
            info = EpisodeInfo(
                episode_id="ep-e2e",
                integration="rebot_b601",
                task="Unscrew the light bulb",
                environment=adapter.description,
                capabilities=["published_observations", "native", "deferred_step_observation"],
                metadata={"motion_enabled": True, "robot_id": "follower1"},
            )
            env_service = EnvironmentService(adapter, info, env_store)
            env_service.initialize()
            actor_service = ActorService(actor_backend, max_batch_size=1, max_sessions=1)
            try:
                with (
                    _BackgroundUvicorn(create_app(build_env_router(env_service))) as env_url,
                    _BackgroundUvicorn(create_app(build_actor_router(actor_service))) as actor_url,
                ):
                    env_client = EnvironmentClient(env_url)
                    connected_info = env_client.connect()
                    episode = Episode(env_client, connected_info, session_dir, artifacts=agent_store)
                    actor_client = ActorClient(actor_url, checkpoint_sha256="2" * 64)
                    binding = create_binding(BINDING_NAME, None, connected_info, actor_client.info)

                    # 1. No-review mode: 6 samples execute with only 1 pre-chunk + 1 post-chunk capture.
                    hw.observe_calls = 0
                    reviewer_off = ChunkReviewer(
                        enabled=False,
                        model="mock",
                        prompt_path=binding.reviewer_prompt,
                        validator=binding.validate_decision,
                    )
                    tools = HybridTools(episode, actor=actor_client, binding=binding, reviewer=reviewer_off)
                    out = tools.actor_act(
                        instruction="Unscrew the light bulb",
                        active_groups=["follower"],
                        actions_per_chunk=6,
                        max_chunks=1,
                    )
                    self.assertTrue(out.success, out.error)
                    self.assertEqual(out.extra["execution"]["executed_actions"], 6)
                    self.assertEqual(out.extra["execution"]["acknowledged_commands"], 6)
                    self.assertEqual(set(actor_backend.last_observation.images), {"front", "side"})
                    self.assertEqual(set(out.extra["image_cameras"]), {"front", "front_low", "side"})
                    self.assertEqual(hw.observe_calls, 2)
                    self.assertEqual(episode.latest_snapshot["state_version"], episode.state.state_version)

                    # 2. Seamless alternation with Direct hold tool.
                    direct = GripperTools(episode, names=("move", "hold"))
                    hold_out = direct.hold(steps=1)
                    self.assertTrue(hold_out.success, hold_out.error)

                    # 3. Mocked reviewer modes: student, stop, edit, eef.
                    dummy_prompt = Path(tmp) / "rev.md"
                    dummy_prompt.write_text("review", encoding="utf-8")
                    reviewer_on = ChunkReviewer(
                        enabled=True,
                        model="mock",
                        prompt_path=dummy_prompt,
                        validator=binding.validate_decision,
                        base_url="http://127.0.0.1:9",
                        api_key="dummy",
                    )
                    tools_rev = HybridTools(episode, actor=actor_client, binding=binding, reviewer=reviewer_on)

                    def _base_assessment(exec_status="progressing", intent_status="aligned"):
                        return {
                            "task_progress": {"verified_completed": [], "currently_attempting": "turn", "remaining": []},
                            "current_subgoal": "turn",
                            "execution_status": exec_status,
                            "execution_evidence": "observed progress",
                            "expected_next_intent": "turn bulb",
                            "predicted_next_intent": "turn bulb",
                            "intent_status": intent_status,
                            "intent_evidence": "checked preview",
                        }

                    for mode_name in ("stop", "student", "edit", "eef"):
                        def _decide(*, context, images, actions_per_chunk, record=None, _mode=mode_name):
                            del images, actions_per_chunk, record
                            cur_arm = context["current_state"]["follower"]
                            dec = {
                                "request_id": context["request_id"],
                                "mode": _mode,
                                "steps": 0 if _mode == "stop" else 2,
                                "reason": f"test {_mode}",
                                "continuation": "phase_complete" if _mode == "stop" else "continue",
                                "assessment": _base_assessment(
                                    exec_status="failed" if _mode in {"edit", "eef"} else "progressing",
                                    intent_status="misaligned" if _mode in {"edit", "eef"} else "aligned",
                                ),
                            }
                            if _mode == "edit":
                                dec["edit"] = {
                                    "follower": {
                                        "delta_position": [0.0, 0.0, 0.01],
                                        "delta_rotation_vector": [0.0, 0.0, 0.0],
                                        "gripper": "keep",
                                    }
                                }
                            elif _mode == "eef":
                                pos = list(cur_arm["control_pose"]["position"])
                                pos[2] += 0.005
                                dec["target"] = {
                                    "follower": {
                                        "position": pos,
                                        "quaternion_wxyz": list(cur_arm["control_pose"]["quaternion"]),
                                        "gripper_closed": False,
                                    }
                                }
                            return dec

                        with patch.object(reviewer_on, "decide", side_effect=_decide):
                            res = tools_rev.actor_act(
                                instruction="Unscrew the light bulb",
                                active_groups=["follower"],
                                actions_per_chunk=4,
                                max_chunks=1,
                            )
                        self.assertTrue(res.success, f"mode={mode_name}: {res.error}")
                        expected_steps = 0 if mode_name == "stop" else 2
                        self.assertEqual(res.extra["execution"]["executed_actions"], expected_steps)

                    reviewer_on.close()
                    actor_client.close()
                    env_client.close()
            finally:
                actor_service.close()
                env_service.close()
                env_store.close()
                agent_store.close()

    def test_spec_exposes_hybrid_and_clean_hybrid(self) -> None:
        spec = get_integration_spec()
        self.assertEqual(set(spec.tool_profiles), {"direct", "clean", "readonly", "hybrid", "clean_hybrid"})


if __name__ == "__main__":
    unittest.main()
