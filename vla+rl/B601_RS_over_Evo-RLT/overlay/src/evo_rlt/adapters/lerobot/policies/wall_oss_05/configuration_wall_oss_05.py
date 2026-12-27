from __future__ import annotations

import json
import logging
import math
import struct
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.datasets.feature_utils import dataset_to_policy_features
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.utils.constants import ACTION, OBS_STATE

if TYPE_CHECKING:
    from transformers import Qwen2_5_VLConfig

log = logging.getLogger(__name__)

DEFAULT_WALL_CAMERA_KEY_MAPPING: dict[str, str] = {
    "observation.images.face_view": "face_view",
    "observation.images.right_wrist_view": "right_wrist_view",
}
B601_CAMERA_KEY_MAPPING: dict[str, str] = {
    "observation.images.front": "face_view",
    "observation.images.side": "right_wrist_view",
}
_EXTENDED_WALL_VOCAB_SIZE = 155765
_DEFAULT_ACTION_TOKEN_ID = 151666
_DEFAULT_PAD_TOKEN_ID = 151643


def _wall_default_recipe() -> dict[str, Any]:
    """Wall's trained subtask wording — token-exact, down to the trailing newline."""
    return {
        "messages": [
            {
                "role": "user",
                "content": "${task}\nPredict the next action in language.\n",
                "stream": "low_level",
            },
            {
                "role": "assistant",
                "content": "${subtask}",
                "stream": "low_level",
                "target": True,
                "if_present": "subtask",
            },
        ]
    }


def _read_safetensors_header(safetensors_path: Path) -> dict[str, Any]:
    with safetensors_path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if not 0 < header_len < 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size {header_len} in {safetensors_path}")
        return json.loads(fh.read(header_len).decode("utf-8"))


def is_raw_wall_oss_05_config_dict(raw: dict[str, Any]) -> bool:
    """Return True when ``raw`` is an unconverted x-square-robot/wall-oss-0.5 config.json."""
    return (
        "type" not in raw
        and raw.get("model_type") == "qwen2_5_vl"
        and "action_hidden_size" in raw
        and "experts" in raw
    )


def adapt_wall_oss_05_raw_config(
    raw: dict[str, Any], model_dir: Path | None = None
) -> dict[str, Any]:
    """Extract or synthesize ``vlm_config`` from either LeRobot or raw author config.json."""
    if raw.get("type") == "wall_oss_05":
        vlm_cfg = raw.get("vlm_config")
        if not isinstance(vlm_cfg, dict):
            raise ValueError("wall_oss_05 config.json is missing vlm_config.")
        return deepcopy(vlm_cfg)

    if not is_raw_wall_oss_05_config_dict(raw):
        raise ValueError(
            "Expected either a LeRobot wall_oss_05 config.json or a raw x-square-robot/wall-oss-0.5 config.json."
        )

    vlm = deepcopy(raw)
    safetensors_vocab: int | None = None
    if model_dir is not None and (model_dir / "model.safetensors").is_file():
        header = _read_safetensors_header(model_dir / "model.safetensors")
        for embed_key in ("model.embed_tokens.weight", "model.model.embed_tokens.weight", "embed_tokens.weight"):
            entry = header.get(embed_key)
            if isinstance(entry, dict) and isinstance(entry.get("shape"), list) and entry["shape"]:
                safetensors_vocab = int(entry["shape"][0])
                break

    if safetensors_vocab is not None:
        vlm["vocab_size"] = safetensors_vocab
    elif int(vlm.get("vocab_size", 0)) < _EXTENDED_WALL_VOCAB_SIZE:
        vlm["vocab_size"] = _EXTENDED_WALL_VOCAB_SIZE

    vlm.setdefault("pad_token_id", int(vlm.get("bos_token_id", _DEFAULT_PAD_TOKEN_ID)))
    vlm.setdefault("action_token_id", _DEFAULT_ACTION_TOKEN_ID)
    return vlm


def load_wall_oss_05_config_from_dir(
    pretrained_path: str | Path,
    cli_overrides: list[str] | None = None,
) -> WallOSS05Config:
    """Load a WallOSS05Config from either a LeRobot checkpoint or a raw author snapshot dir."""
    import draccus

    model_dir = Path(pretrained_path)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))

    if is_raw_wall_oss_05_config_dict(raw):
        payload: dict[str, Any] = {
            "pretrained_name_or_path": str(model_dir.resolve()),
            "vlm_config": adapt_wall_oss_05_raw_config(raw, model_dir=model_dir),
        }
    else:
        payload = dict(raw)
        payload.pop("type", None)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(payload, tmp)
        tmp_path = Path(tmp.name)
    try:
        with draccus.config_type("json"):
            cfg = draccus.parse(WallOSS05Config, str(tmp_path), args=list(cli_overrides or []))
    finally:
        tmp_path.unlink(missing_ok=True)

    if (model_dir / "tokenizer.json").is_file() and (
        (model_dir / "preprocessor_config.json").is_file()
        or (model_dir / "processor_config.json").is_file()
    ):
        cfg.pretrained_name_or_path = str(model_dir.resolve())
    return cfg


@PreTrainedConfig.register_subclass("wall_oss_05")
@dataclass
class WallOSS05Config(PreTrainedConfig):
    """LeRobot configuration for the Wall-OSS-0.5 VLA backbone."""

    pretrained_name_or_path: str = "lerobot/wall-oss-0.5"
    pretrained_revision: str | None = None
    tokenizer_revision: str | None = None
    dtype: str = "bfloat16"
    vlm_config: dict[str, Any] | None = None
    n_obs_steps: int = 1
    chunk_size: int = 32
    n_action_steps: int = 32
    max_action_dim: int = 26
    max_state_dim: int = 26
    postprocess_action_dim: int | None = None
    num_inference_timesteps: int = 10
    action_branch: str = "flow"
    use_language_recipe: bool = False
    recipe_path: str | None = None
    recipe: dict[str, Any] | None = field(default_factory=_wall_default_recipe)
    tokenizer_max_length: int = 1000
    text_temperature: float = 0.0
    text_top_p: float = 1.0
    flow_loss_weight: float = 1.0
    text_loss_weight: float = 0.1
    gradient_checkpointing: bool = False
    use_relative_actions: bool = False
    relative_exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    action_feature_names: list[str] | None = None
    state_to_action_scale: list[float] | None = None
    inference_padding: str = "original"
    rtc_config: RTCConfig | None = None
    rtc_fps: float = 30.0
    rtc_action_queue_size_to_get_new_actions: int | None = None
    rtc_guidance_mode: str = "lerobot"
    rtc_latency_budget_s: float = 0.35
    rtc_guard_s: float = 0.10
    rtc_blend_steps: int = 6
    rtc_replan_interval_s: float = 0.35

    camera_key_mapping: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_WALL_CAMERA_KEY_MAPPING)
    )

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )

    optimizer_lr: float = 5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-8
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 1000
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 1e-6

    @classmethod
    def ensure_registered(cls) -> None:
        PreTrainedConfig._choice_registry["wall_oss_05"] = cls

    @property
    def type(self) -> str:
        return "wall_oss_05"

    def __post_init__(self) -> None:
        self.ensure_registered()
        if isinstance(self.dtype, torch.dtype):
            self.dtype = str(self.dtype).removeprefix("torch.")
        elif self.dtype is None:
            self.dtype = "bfloat16"
        if self.dtype not in ("bfloat16", "float32", "float16"):
            raise ValueError(f"Unsupported dtype {self.dtype!r}; expected bfloat16, float32, or float16.")

        super().__post_init__()

        cameras_by_slot = {slot: key for key, slot in self.camera_key_mapping.items()}
        self.camera_key_mapping = {key: slot for slot, key in cameras_by_slot.items()}

        if self.recipe_path is not None:
            recipe_file = Path(self.recipe_path)
            if not recipe_file.is_file():
                raise FileNotFoundError(f"recipe_path does not exist: {recipe_file}")
            text = recipe_file.read_text(encoding="utf-8")
            if recipe_file.suffix.lower() in {".yaml", ".yml"}:
                import yaml

                self.recipe = yaml.safe_load(text)
            else:
                self.recipe = json.loads(text)

        if self.max_action_dim != 26 or self.max_state_dim != 26:
            raise ValueError("Wall-OSS-0.5 has a fixed 26D action/state contract.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps cannot exceed chunk_size.")
        if self.action_branch != "flow":
            raise ValueError(
                "The public checkpoint exposes only continuous flow deployment."
            )
        if self.num_inference_timesteps != 10:
            raise ValueError("The checkpoint uses exactly 10 Euler flow steps.")
        if self.tokenizer_max_length < self.chunk_size + 1:
            raise ValueError("tokenizer_max_length must leave room for the action chunk.")
        if self.flow_loss_weight < 0 or self.text_loss_weight < 0:
            raise ValueError("Wall loss weights must be non-negative.")
        if self.flow_loss_weight == 0 and self.text_loss_weight == 0:
            raise ValueError("At least one Wall training loss must be enabled.")
        if self.text_temperature < 0:
            raise ValueError("text_temperature must be non-negative.")
        if not 0 < self.text_top_p <= 1:
            raise ValueError("text_top_p must be in (0, 1].")
        if self.inference_padding not in ("zero", "original"):
            raise ValueError(
                f"inference_padding must be 'zero' or 'original', got {self.inference_padding!r}."
            )
        if self.rtc_fps <= 0:
            raise ValueError(f"rtc_fps must be positive, got {self.rtc_fps}.")
        if (
            self.rtc_action_queue_size_to_get_new_actions is not None
            and self.rtc_action_queue_size_to_get_new_actions <= 0
        ):
            raise ValueError(
                "rtc_action_queue_size_to_get_new_actions must be positive when set, "
                f"got {self.rtc_action_queue_size_to_get_new_actions}."
            )
        if self.rtc_guidance_mode not in ("lerobot", "pi_vjp"):
            raise ValueError(
                f"rtc_guidance_mode must be 'lerobot' or 'pi_vjp', got {self.rtc_guidance_mode!r}."
            )
        if not math.isfinite(self.rtc_latency_budget_s) or self.rtc_latency_budget_s < 0:
            raise ValueError(
                f"rtc_latency_budget_s must be finite and non-negative, got {self.rtc_latency_budget_s}."
            )
        if not math.isfinite(self.rtc_guard_s) or self.rtc_guard_s < 0:
            raise ValueError(f"rtc_guard_s must be finite and non-negative, got {self.rtc_guard_s}.")
        if isinstance(self.rtc_blend_steps, bool) or int(self.rtc_blend_steps) < 1:
            raise ValueError(f"rtc_blend_steps must be >= 1, got {self.rtc_blend_steps}.")
        if not math.isfinite(self.rtc_replan_interval_s) or self.rtc_replan_interval_s < 0:
            raise ValueError(
                f"rtc_replan_interval_s must be finite and non-negative, got {self.rtc_replan_interval_s}."
            )

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    @property
    def vlm_backbone_config(self) -> Qwen2_5_VLConfig:
        from transformers import Qwen2_5_VLConfig

        if self.vlm_config is None:
            raise ValueError("WallOSS05Config.vlm_config must be loaded from a pretrained checkpoint.")
        return Qwen2_5_VLConfig.from_dict(deepcopy(self.vlm_config))

    def resolve_camera_key_mapping(self, image_features: set[str]) -> None:
        """Auto-map B601 dual cameras (front/side) when the untouched HF camera defaults don't match."""
        if not image_features:
            return
        if set(self.camera_key_mapping).issubset(image_features):
            return
        if (
            self.camera_key_mapping == DEFAULT_WALL_CAMERA_KEY_MAPPING
            and set(B601_CAMERA_KEY_MAPPING).issubset(image_features)
        ):
            log.info(
                "Auto-mapping B601 camera features %s -> Wall-OSS slots %s",
                sorted(B601_CAMERA_KEY_MAPPING),
                list(B601_CAMERA_KEY_MAPPING.values()),
            )
            self.camera_key_mapping = dict(B601_CAMERA_KEY_MAPPING)

    def validate_features(self) -> None:
        if not self.input_features or not self.output_features:
            raise ValueError("Wall-OSS-0.5 input_features and output_features must be resolved first.")
        image_features = {key for key, feat in self.input_features.items() if feat.type == FeatureType.VISUAL}
        self.resolve_camera_key_mapping(image_features)
        missing_cameras = sorted(set(self.camera_key_mapping) - image_features)
        if missing_cameras:
            raise ValueError(
                f"Configured Wall-OSS-0.5 cameras are absent from input_features: {missing_cameras}"
            )
        if OBS_STATE not in self.input_features:
            raise ValueError("Wall-OSS-0.5 requires observation.state.")
        if ACTION not in self.output_features:
            raise ValueError("Wall-OSS-0.5 requires an action output feature.")

        state_dim = self.input_features[OBS_STATE].shape[-1]
        action_dim = self.output_features[ACTION].shape[-1]
        if state_dim > self.max_state_dim or action_dim > self.max_action_dim:
            raise ValueError(
                "Wall-OSS-0.5 state/action features cannot exceed the fixed 26D contract; "
                f"got {state_dim}D state and {action_dim}D action."
            )
        if self.postprocess_action_dim is not None and (
            self.postprocess_action_dim < 1 or self.postprocess_action_dim > self.max_action_dim
        ):
            raise ValueError(
                f"postprocess_action_dim must be in [1, {self.max_action_dim}], "
                f"got {self.postprocess_action_dim}."
            )

    def set_dataset_feature_metadata(self, features: dict[str, dict[str, Any]]) -> None:
        """Resolve native state, action, and camera features when fine-tuning a checkpoint."""
        from evo_rlt.adapters.lerobot.policies.relative_action_processor import (
            B601_STATE_TO_ACTION_SCALE,
            is_b601_dataset_or_features,
        )

        converted: dict[str, PolicyFeature] = dataset_to_policy_features(features)
        self.input_features = {
            key: feature for key, feature in converted.items() if feature.type is not FeatureType.ACTION
        }
        action_feats = {
            key: feature for key, feature in converted.items() if feature.type is FeatureType.ACTION
        }
        if action_feats:
            self.output_features = action_feats
        action_meta = features.get(ACTION)
        if isinstance(action_meta, dict) and action_meta.get("names") is not None:
            self.action_feature_names = list(action_meta["names"])
        if self.state_to_action_scale is None and is_b601_dataset_or_features(features):
            self.state_to_action_scale = list(B601_STATE_TO_ACTION_SCALE)
        image_features = {key for key, feat in self.input_features.items() if feat.type == FeatureType.VISUAL}
        self.resolve_camera_key_mapping(image_features)

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
