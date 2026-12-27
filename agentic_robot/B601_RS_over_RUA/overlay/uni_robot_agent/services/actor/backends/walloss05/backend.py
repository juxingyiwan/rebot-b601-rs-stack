"""Standalone Wall-OSS-0.5 ActorBackend behind the shared uni-robot-agent actor service."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
from PIL import Image
import torch

from uni_robot_agent.services.actor.backend import ActorWork
from uni_robot_agent.services.actor.contracts import ActorInfo, NumericChunk
from uni_robot_agent.services.actor.images import decode_image
from uni_robot_agent.services.errors import ServiceError

from .config import WallOSS05Config, identify_checkpoint
from .model import load_walloss05_model
from .processor import WallOSS05Processor


@dataclass
class _SessionState:
    sequence: int = 0


class WallOSS05Backend:
    """Exclusive single-session Wall-OSS-0.5 flow-matching actor backend."""

    def __init__(self, config: WallOSS05Config) -> None:
        self.config = config
        checkpoint_dir = Path(config.checkpoint).expanduser().resolve(strict=True)
        actual_sha = identify_checkpoint(checkpoint_dir)
        if actual_sha != config.checkpoint_sha256:
            raise ValueError(
                f"Wall-OSS-0.5 checkpoint SHA-256 mismatch: expected {config.checkpoint_sha256}, "
                f"got {actual_sha}"
            )
        meta = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
        if meta.get("type") != "wall_oss_05":
            raise ValueError(f"Expected wall_oss_05 checkpoint config, got {meta.get('type')!r}")

        self.processor = WallOSS05Processor(checkpoint_dir, meta)
        profile = config.profile
        if self.processor.chunk_size != profile.action_horizon:
            raise ValueError(
                f"Checkpoint chunk_size ({self.processor.chunk_size}) does not match "
                f"profile action_horizon ({profile.action_horizon})"
            )
        if self.processor.state_dim != len(profile.observation_fields):
            raise ValueError(
                f"Checkpoint state dim ({self.processor.state_dim}) does not match "
                f"profile observation_fields ({len(profile.observation_fields)})"
            )
        if self.processor.action_dim != len(profile.action_fields):
            raise ValueError(
                f"Checkpoint action dim ({self.processor.action_dim}) does not match "
                f"profile action_fields ({len(profile.action_fields)})"
            )
        if set(config.camera_mapping.values()) != set(self.processor.camera_key_mapping):
            raise ValueError(
                f"camera_mapping values {sorted(config.camera_mapping.values())} do not match "
                f"checkpoint cameras {sorted(self.processor.camera_key_mapping)}"
            )

        self.num_inference_timesteps = int(
            config.num_inference_timesteps
            if config.num_inference_timesteps is not None
            else meta.get("num_inference_timesteps", 10)
        )
        self.device = torch.device(config.device)
        self.model, self.loading = load_walloss05_model(
            checkpoint_dir,
            meta,
            device=config.device,
            dtype_name=config.dtype,
            attn_implementation=config.attn_implementation,
        )
        if self.model.action_token_id != self.processor.action_token_id:
            raise ValueError(
                f"Model action_token_id ({self.model.action_token_id}) differs from "
                f"tokenizer ({self.processor.action_token_id})"
            )

        self.info = ActorInfo(
            model=config.model,
            runtime=config.runtime,
            model_id=hashlib.sha256(
                json.dumps(config.identity(), sort_keys=True).encode("utf-8")
            ).hexdigest(),
            checkpoint_sha256=actual_sha,
            model_config_name=config.model_config_name,
            profile=profile,
            policy_rng_seed=config.policy_rng_seed,
        )
        self._lock = threading.Lock()
        self._active: _SessionState | None = None
        self._closed = False

    def create_session(self) -> _SessionState:
        with self._lock:
            if self._closed or self._active is not None:
                raise ServiceError(
                    "upstream_unavailable",
                    "Wall-OSS-0.5 requires an exclusive healthy session",
                    status=409,
                    details={"accepted": False},
                )
            self._active = _SessionState()
            return self._active

    def close_session(self, state: _SessionState) -> None:
        with self._lock:
            if state is self._active:
                self._active = None

    def predict_batch(self, requests: Sequence[ActorWork]) -> list[NumericChunk | Exception]:
        if len(requests) != 1:
            return [ValueError("Wall-OSS-0.5 admits one request at a time") for _ in requests]
        work = requests[0]
        with self._lock:
            if self._closed or self._active is None or work.state is not self._active:
                return [RuntimeError("Wall-OSS-0.5 session is unavailable")]
            try:
                obs = work.observation
                raw_state = np.asarray(obs.state, dtype=np.float32)
                images_by_feature = {
                    self.config.camera_mapping[name]: Image.fromarray(decode_image(obs.images[name]), mode="RGB")
                    for name in self.config.profile.cameras
                }
                model_inputs = self.processor.prepare(
                    raw_state=raw_state,
                    images_by_feature=images_by_feature,
                    instruction=obs.instruction,
                    device=self.device,
                )
                seed = self.config.policy_rng_seed + work.state.sequence
                devices = [self.device.index or 0] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    if self.device.type == "cuda":
                        torch.cuda.manual_seed(seed)
                    normalized = self.model.generate_flow_action(
                        action_horizon=self.processor.chunk_size,
                        num_inference_timesteps=self.num_inference_timesteps,
                        **model_inputs,
                    )
                actions = self.processor.postprocess(normalized, raw_state)
                work.state.sequence += 1
                return [
                    NumericChunk(
                        actions=actions.tolist(),
                        evidence={"loading": self.loading, "rng_seed": seed},
                    )
                ]
            except Exception as exc:  # noqa: BLE001 - report inference errors via service receipts
                return [exc]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._active = None
            self.model = None
