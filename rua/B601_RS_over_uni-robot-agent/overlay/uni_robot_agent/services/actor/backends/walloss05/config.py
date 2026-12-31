"""Typed configuration and canonical checkpoint identity for Wall-OSS-0.5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from uni_robot_agent.services.actor.contracts import ActorProfile

CANONICAL_FILES: tuple[str, ...] = (
    "config.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
)


def canonical_checkpoint_files(checkpoint: Path) -> list[Path]:
    """Return sorted canonical files inside a Wall-OSS-0.5 checkpoint directory."""
    root = Path(checkpoint).expanduser().resolve(strict=True)
    if not (root / "config.json").is_file() or not (root / "model.safetensors").is_file():
        raise ValueError("Wall-OSS-0.5 checkpoint requires config.json and model.safetensors")
    selected: dict[str, Path] = {}
    for name in CANONICAL_FILES:
        candidate = root / name
        if candidate.is_file():
            selected[name] = candidate
    for proc_json in ("policy_preprocessor.json", "policy_postprocessor.json"):
        path = root / proc_json
        if not path.is_file():
            continue
        spec = json.loads(path.read_text(encoding="utf-8"))
        for step in spec.get("steps", ()):
            state_file = step.get("state_file")
            if not state_file:
                continue
            target = (root / state_file).resolve(strict=True)
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Invalid processor state file reference: {state_file!r}")
            selected[target.relative_to(root).as_posix()] = target
    return [selected[key] for key in sorted(selected)]


def identify_checkpoint(checkpoint: Path) -> str:
    """Compute a deterministic SHA-256 identity across canonical checkpoint files."""
    root = Path(checkpoint).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    for path in canonical_checkpoint_files(root):
        relative = path.relative_to(root).as_posix()
        file_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                file_digest.update(block)
        digest.update(relative.encode("utf-8") + b"\0" + file_digest.digest())
    return digest.hexdigest()


class WallOSS05Config(BaseModel):
    """Configuration for serving one standalone Wall-OSS-0.5 policy."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: str = "wall_oss_05"
    runtime: Literal["walloss05_torch"] = "walloss05_torch"
    checkpoint: Path
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_config_name: str = Field(min_length=1)
    profile: ActorProfile
    camera_mapping: dict[str, str]
    device: str = "cuda:0"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    policy_rng_seed: int = 0
    num_inference_timesteps: int | None = Field(default=None, gt=0, le=200)
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"

    @model_validator(mode="after")
    def validate_cameras(self) -> WallOSS05Config:
        if (
            any(not k or not v for k, v in self.camera_mapping.items())
            or set(self.camera_mapping) != set(self.profile.cameras)
            or len(set(self.camera_mapping.values())) != len(self.camera_mapping)
        ):
            raise ValueError(
                "Wall-OSS-0.5 camera_mapping must map each profile camera to a unique feature key"
            )
        return self

    def identity(self) -> dict:
        """Return semantic model identity excluding host-local path and device."""
        return self.model_dump(mode="json", exclude={"checkpoint", "device"})


def resolve_config(settings: dict) -> WallOSS05Config:
    return WallOSS05Config.model_validate(settings)


def service_limits(config: WallOSS05Config) -> dict[str, int]:
    del config
    return {"max_batch_size": 1, "max_sessions": 1}
