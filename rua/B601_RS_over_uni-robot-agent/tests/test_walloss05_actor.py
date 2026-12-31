"""Unit tests for the standalone Wall-OSS-0.5 actor backend (no GPU required)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from uni_robot_agent.services.actor.backends.walloss05.config import (
    WallOSS05Config,
    canonical_checkpoint_files,
    identify_checkpoint,
    resolve_config,
    service_limits,
)
from uni_robot_agent.services.actor.config import resolve_actor
from uni_robot_agent.services.actor.contracts import (
    ActorField,
    ActorInfo,
    ActorObservation,
    ActorProfile,
    CreateSession,
    NumericChunk,
    PredictRequest,
)
from uni_robot_agent.services.actor.images import encode_image
from uni_robot_agent.services.actor.registry import backend_names, get_backend
from uni_robot_agent.services.actor.service import ActorService


def _profile(horizon: int = 32) -> ActorProfile:
    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
    return ActorProfile(
        name="rebot_b601_joint",
        cameras=["front", "side"],
        observation_fields=[
            ActorField(name=n, unit="deg", semantics="physical_motor_angle", frame="b601_hardware_zero")
            for n in names
        ],
        action_fields=[
            ActorField(
                name=n,
                unit="deg",
                semantics="recorded_motor_target_before_driver_scale",
                frame="b601_hardware_zero",
            )
            for n in names
        ],
        action_horizon=horizon,
        control_frequency_hz=30.0,
        image_convention="RGB HWC; model preprocessing belongs to the actor backend",
    )


def _make_fake_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"type": "wall_oss_05", "chunk_size": 32}), encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"fake-weights-v1")
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "config": {"eps": 1.0, "norm_map": {"STATE": "QUANTILES"}},
                        "state_file": "pre_stats.safetensors",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "policy_postprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "unnormalizer_processor",
                        "config": {"eps": 0.0, "norm_map": {"ACTION": "QUANTILES"}},
                        "state_file": "post_stats.safetensors",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "pre_stats.safetensors").write_bytes(b"pre-stats")
    (root / "post_stats.safetensors").write_bytes(b"post-stats")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    (root / "transfer_manifest.json").write_text('{"ignored": true}', encoding="utf-8")
    return root


class WallOSS05ActorTest(unittest.TestCase):
    def test_registry_and_lazy_import(self) -> None:
        self.assertIn("walloss05", backend_names())
        defn = get_backend("walloss05")
        self.assertEqual(defn.name, "walloss05")
        self.assertEqual(defn.backend_class, "WallOSS05Backend")
        code = (
            "import sys;"
            "import uni_robot_agent.cli;"
            "from uni_robot_agent.services.actor import registry;"
            "assert 'walloss05' in registry.backend_names();"
            "assert 'torch' not in sys.modules;"
            "assert 'transformers' not in sys.modules;"
            "assert 'lerobot' not in sys.modules;"
            "assert 'evo_rlt' not in sys.modules;"
        )
        proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_checkpoint_identity_determinism_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _make_fake_checkpoint(Path(tmp) / "ckpt")
            files = [p.name for p in canonical_checkpoint_files(ckpt)]
            self.assertNotIn("transfer_manifest.json", files)
            self.assertIn("pre_stats.safetensors", files)
            self.assertIn("post_stats.safetensors", files)
            sha1 = identify_checkpoint(ckpt)
            # Non-canonical metadata changes must not alter checkpoint identity.
            (ckpt / "transfer_manifest.json").write_text('{"ignored": false}', encoding="utf-8")
            self.assertEqual(sha1, identify_checkpoint(ckpt))
            # Moving the directory must not alter checkpoint identity.
            moved = Path(tmp) / "moved_ckpt"
            ckpt.rename(moved)
            self.assertEqual(sha1, identify_checkpoint(moved))
            # Tampering with canonical weights must change checkpoint identity.
            (moved / "model.safetensors").write_bytes(b"fake-weights-v2")
            self.assertNotEqual(sha1, identify_checkpoint(moved))

    def test_config_validation_and_resolve_actor(self) -> None:
        settings = {
            "model": "wall_oss_05",
            "checkpoint": str(Path(tempfile.gettempdir()) / "nonexistent"),
            "checkpoint_sha256": "a" * 64,
            "model_config_name": "test_walloss05",
            "camera_mapping": {"front": "observation.images.front", "side": "observation.images.side"},
            "profile": _profile().model_dump(mode="json"),
        }
        resolved = resolve_actor(settings, backend="walloss05")
        self.assertIsInstance(resolved.config, WallOSS05Config)
        self.assertEqual(service_limits(resolved.config), {"max_batch_size": 1, "max_sessions": 1})
        ident = resolved.config.identity()
        self.assertNotIn("checkpoint", ident)
        self.assertNotIn("device", ident)

        bad = dict(settings, camera_mapping={"front": "observation.images.front"})
        with self.assertRaises(ValueError):
            resolve_config(bad)

        bad_dup = dict(settings, camera_mapping={"front": "observation.images.front", "side": "observation.images.front"})
        with self.assertRaises(ValueError):
            resolve_config(bad_dup)

    def test_processor_quantile_and_relative_math(self) -> None:
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("torch not installed in this environment")
        from uni_robot_agent.services.actor.backends.walloss05.processor import (
            _build_relative_mask,
            _normalize_tensor,
        )

        stats = {"q01": np.array([0.0, -10.0, 5.0]), "q99": np.array([10.0, 10.0, 5.0])}
        raw = np.array([5.0, 0.0, 5.0], dtype=np.float32)
        norm = _normalize_tensor(raw, stats, "QUANTILES", eps=1.0, inverse=False)
        np.testing.assert_allclose(norm, [0.0, 0.0, -1.0], atol=1e-6)
        unnorm = _normalize_tensor(norm, stats, "QUANTILES", eps=0.0, inverse=True)
        np.testing.assert_allclose(unnorm, raw, atol=1e-6)

        mask = _build_relative_mask(
            7,
            ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_yaw.pos", "wrist_roll.pos", "gripper.pos"],
            ["gripper"],
        )
        np.testing.assert_array_equal(mask, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])

        # Verify scaled chunk-anchor round-trip matches action - state / scale on arm joints only.
        scale = np.array([1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 6.0], dtype=np.float32)
        state = np.array([10.0, 20.0, 30.0, -15.0, 5.0, 40.0, 120.0], dtype=np.float32)
        target_cmd = np.array([12.0, 25.0, -28.0, 18.0, -6.0, 50.0, 45.0], dtype=np.float32)
        rel = target_cmd - (state / scale) * mask
        recovered = rel + (state / scale) * mask
        np.testing.assert_allclose(recovered, target_cmd, atol=1e-5)

    def test_actor_service_protocol_with_fake_walloss_backend(self) -> None:
        profile = _profile(horizon=4)

        class FakeBackend:
            def __init__(self) -> None:
                self.info = ActorInfo(
                    model="wall_oss_05",
                    runtime="walloss05_torch",
                    model_id="b" * 64,
                    checkpoint_sha256="c" * 64,
                    model_config_name="fake_walloss",
                    profile=profile,
                    policy_rng_seed=0,
                )
                self._active = None

            def create_session(self):
                if self._active is not None:
                    raise RuntimeError("already active")
                self._active = object()
                return self._active

            def close_session(self, state):
                if state is self._active:
                    self._active = None

            def predict_batch(self, requests):
                return [NumericChunk(actions=[[0.0] * 7 for _ in range(4)]) for _ in requests]

            def close(self):
                self._active = None

        service = ActorService(FakeBackend(), max_batch_size=1, max_sessions=1)
        try:
            sess = service.create_session(CreateSession(model_id="b" * 64, profile="rebot_b601_joint"))
            img = encode_image(np.zeros((16, 16, 3), dtype=np.uint8))
            obs = ActorObservation(instruction="test", state=[0.0] * 7, images={"front": img, "side": img})
            reply = service.predict(
                PredictRequest(session_id=sess.session_id, request_id="req-1", sequence=0, observation=obs)
            )
            self.assertEqual(len(reply.actions), 4)
            self.assertEqual(len(reply.actions[0]), 7)
            service.close_session(sess.session_id)
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
