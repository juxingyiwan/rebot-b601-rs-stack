"""Standalone Wall-OSS-0.5 preprocessing and postprocessing from checkpoint metadata."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch import Tensor

WALL_OSS_ACTION_TOKEN = "<|action|>"
WALL_OSS_IMAGE_TOKEN = "<|image_pad|>"
WALL_OSS_PROPRIO_TOKEN = "<|propri|>"

_CAMERA_LABELS = {
    "face_view": "front view",
    "right_wrist_view": "right wrist view",
    "left_wrist_view": "left wrist view",
}


def _normalize_tensor(
    value: np.ndarray,
    stats: dict[str, np.ndarray],
    mode: str,
    eps: float,
    *,
    inverse: bool = False,
) -> np.ndarray:
    if mode == "IDENTITY":
        return value
    if mode == "QUANTILES":
        q01 = stats["q01"]
        q99 = stats["q99"]
        denom = q99 - q01
        denom = np.where(denom == 0.0, eps, denom)
        if inverse:
            return (value + 1.0) * denom / 2.0 + q01
        return 2.0 * (value - q01) / denom - 1.0
    if mode == "MIN_MAX":
        low = stats["min"]
        high = stats["max"]
        denom = high - low
        denom = np.where(denom == 0.0, eps, denom)
        if inverse:
            return (value + 1.0) / 2.0 * denom + low
        return 2.0 * (value - low) / denom - 1.0
    if mode == "MEAN_STD":
        mean = stats["mean"]
        std = stats["std"]
        if inverse:
            return value * std + mean
        return (value - mean) / (std + eps)
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def _extract_feature_stats(tensors: dict[str, Tensor], prefix: str) -> dict[str, np.ndarray]:
    head = prefix + "."
    return {
        key[len(head) :]: value.detach().cpu().to(dtype=torch.float32).numpy()
        for key, value in tensors.items()
        if key.startswith(head)
    }


def _build_relative_mask(
    dims: int,
    action_names: Sequence[str] | None,
    exclude_joints: Sequence[str],
) -> np.ndarray:
    excluded = set(exclude_joints)
    mask = np.ones(dims, dtype=np.float32)
    if action_names:
        for idx in range(min(dims, len(action_names))):
            name = action_names[idx]
            stem = name.removesuffix(".pos")
            if name in excluded or stem in excluded:
                mask[idx] = 0.0
    else:
        for item in exclude_joints:
            if isinstance(item, str) and item.isdigit() and int(item) < dims:
                mask[int(item)] = 0.0
    return mask


def _resize_image_long_edge(image: Image.Image, target: int = 448) -> Image.Image:
    width, height = image.size
    if width > height:
        size = (target, int(target * height / width))
    else:
        size = (int(target * width / height), target)
    return image.resize(size)


def _load_local_qwen_processor(checkpoint_dir: Path):
    from transformers import Qwen2_5_VLProcessor

    kwargs = {"local_files_only": True}
    try:
        proc = Qwen2_5_VLProcessor.from_pretrained(str(checkpoint_dir), fix_mistral_regex=True, **kwargs)
    except TypeError:
        proc = Qwen2_5_VLProcessor.from_pretrained(str(checkpoint_dir), **kwargs)
    proc.tokenizer.add_tokens([WALL_OSS_PROPRIO_TOKEN, WALL_OSS_ACTION_TOKEN])
    proc.tokenizer.padding_side = "left"
    return proc


class WallOSS05Processor:
    """Self-contained Wall-OSS-0.5 preprocessor and postprocessor."""

    def __init__(self, checkpoint_dir: Path, checkpoint_meta: dict[str, Any]) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.chunk_size = int(checkpoint_meta["chunk_size"])
        self.max_state_dim = int(checkpoint_meta.get("max_state_dim", 26))
        self.max_action_dim = int(checkpoint_meta.get("max_action_dim", 26))
        self.tokenizer_max_length = int(checkpoint_meta.get("tokenizer_max_length", 1000))
        self.camera_key_mapping: dict[str, str] = dict(checkpoint_meta["camera_key_mapping"])
        self.state_dim = int(checkpoint_meta["input_features"]["observation.state"]["shape"][0])
        self.action_dim = int(checkpoint_meta["output_features"]["action"]["shape"][0])

        pre_spec = json.loads((checkpoint_dir / "policy_preprocessor.json").read_text(encoding="utf-8"))
        post_spec = json.loads((checkpoint_dir / "policy_postprocessor.json").read_text(encoding="utf-8"))

        pre_norm = next(s for s in pre_spec["steps"] if s["registry_name"] == "normalizer_processor")
        post_norm = next(s for s in post_spec["steps"] if s["registry_name"] == "unnormalizer_processor")
        self.pre_eps = float(pre_norm["config"].get("eps", 1.0))
        self.post_eps = float(post_norm["config"].get("eps", 0.0))
        self.state_norm_mode = str(pre_norm["config"]["norm_map"]["STATE"])
        self.action_norm_mode = str(post_norm["config"]["norm_map"]["ACTION"])
        self.clamp_normalized = any(
            s["registry_name"] == "wall_oss_05_clamp_normalized" for s in pre_spec["steps"]
        )

        pre_tensors = load_file(str(checkpoint_dir / pre_norm["state_file"]), device="cpu")
        post_tensors = load_file(str(checkpoint_dir / post_norm["state_file"]), device="cpu")
        self.state_stats = _extract_feature_stats(pre_tensors, "observation.state")
        self.action_stats = _extract_feature_stats(post_tensors, "action")

        rel_step = next(
            (s for s in pre_spec["steps"] if s["config"].get("state_to_action_scale") is not None),
            None,
        )
        if rel_step is not None and rel_step["config"].get("enabled", False):
            rel_cfg = rel_step["config"]
            self.use_relative_actions = True
            self.relative_exclude_joints = list(rel_cfg.get("exclude_joints", ["gripper"]))
            self.action_feature_names = rel_cfg.get("action_names")
            raw_scale = rel_cfg.get("state_to_action_scale")
            self.state_to_action_scale = (
                np.asarray(raw_scale, dtype=np.float32) if raw_scale is not None else None
            )
        else:
            self.use_relative_actions = bool(checkpoint_meta.get("use_relative_actions", False))
            self.relative_exclude_joints = list(checkpoint_meta.get("relative_exclude_joints", ["gripper"]))
            self.action_feature_names = checkpoint_meta.get("action_feature_names")
            raw_scale = checkpoint_meta.get("state_to_action_scale")
            self.state_to_action_scale = (
                np.asarray(raw_scale, dtype=np.float32) if raw_scale is not None else None
            )

        self.relative_mask = _build_relative_mask(
            self.action_dim, self.action_feature_names, self.relative_exclude_joints
        )
        if self.state_to_action_scale is not None:
            if (
                self.state_to_action_scale.shape[0] < self.action_dim
                or not np.isfinite(self.state_to_action_scale).all()
                or (self.state_to_action_scale == 0).any()
            ):
                raise ValueError("Invalid state_to_action_scale in Wall-OSS-0.5 checkpoint")

        self.qwen_processor = _load_local_qwen_processor(checkpoint_dir)
        self.action_token_id = int(self.qwen_processor.tokenizer.convert_tokens_to_ids(WALL_OSS_ACTION_TOKEN))
        self.bins = np.linspace(-1.0, 1.0, 513)[:-1]

    def _observation_prompt(self) -> str:
        prompt = "Observation:"
        for camera_slot in self.camera_key_mapping.values():
            label = _CAMERA_LABELS.get(camera_slot, camera_slot.replace("_", " "))
            prompt += f" {label}: <|vision_start|>{WALL_OSS_IMAGE_TOKEN}<|vision_end|>"
        return prompt

    def prepare(
        self,
        *,
        raw_state: np.ndarray,
        images_by_feature: dict[str, Image.Image],
        instruction: str,
        device: torch.device,
    ) -> dict[str, Tensor]:
        if raw_state.shape != (self.state_dim,) or not np.isfinite(raw_state).all():
            raise ValueError(f"Expected finite state of shape ({self.state_dim},), got {raw_state.shape}")
        if set(images_by_feature) != set(self.camera_key_mapping):
            raise ValueError(
                f"Expected cameras {sorted(self.camera_key_mapping)}, got {sorted(images_by_feature)}"
            )

        norm_state = _normalize_tensor(
            raw_state.astype(np.float32), self.state_stats, self.state_norm_mode, self.pre_eps, inverse=False
        )
        if self.clamp_normalized:
            norm_state = np.clip(norm_state, -1.0, 1.0)
        padded_state = np.zeros(self.max_state_dim, dtype=np.float32)
        padded_state[: self.state_dim] = norm_state

        pil_images = [
            _resize_image_long_edge(images_by_feature[key].convert("RGB"), target=448)
            for key in self.camera_key_mapping
        ]
        image_inputs = self.qwen_processor.image_processor(images=pil_images, return_tensors="pt")

        prefix = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{self._observation_prompt()}\n"
            f"Instruction: {instruction}\nPredict the next action in robot action.\n"
            f"Proprioception: {WALL_OSS_PROPRIO_TOKEN}\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        merge_size = int(self.qwen_processor.image_processor.merge_size)
        image_index = 0
        while WALL_OSS_IMAGE_TOKEN in prefix:
            count = int(image_inputs["image_grid_thw"][image_index].prod() // (merge_size**2))
            prefix = prefix.replace(WALL_OSS_IMAGE_TOKEN, "<|wall_image_placeholder|>" * count, 1)
            image_index += 1
        prefix = prefix.replace("<|wall_image_placeholder|>", WALL_OSS_IMAGE_TOKEN)
        discrete = np.clip(
            np.asarray(np.digitize(padded_state[None, :], bins=self.bins)) - 1,
            0,
            len(self.bins) - 2,
        )
        prefix = prefix.replace(WALL_OSS_PROPRIO_TOKEN, " ".join(map(str, discrete[0])))
        full_text = prefix + (WALL_OSS_ACTION_TOKEN * self.chunk_size)

        text_inputs = self.qwen_processor.tokenizer(
            [full_text],
            return_tensors="pt",
            padding=True,
            padding_side="left",
            truncation=True,
            max_length=self.tokenizer_max_length,
        )
        input_ids = text_inputs["input_ids"]
        dof_mask = (torch.arange(self.max_action_dim) < self.action_dim).expand(1, self.chunk_size, -1).clone()
        return {
            "input_ids": input_ids.to(device),
            "attention_mask": text_inputs["attention_mask"].to(device),
            "pixel_values": image_inputs["pixel_values"].to(device),
            "image_grid_thw": image_inputs["image_grid_thw"].to(device),
            "moe_token_types": (input_ids == self.action_token_id).to(device),
            "dof_mask": dof_mask.to(device),
        }

    def postprocess(self, normalized_actions: Tensor, anchor_raw_state: np.ndarray) -> np.ndarray:
        cropped = normalized_actions[0, :, : self.action_dim].detach().float().cpu().numpy()
        actions = _normalize_tensor(
            cropped, self.action_stats, self.action_norm_mode, self.post_eps, inverse=True
        )
        if self.use_relative_actions:
            anchor = anchor_raw_state[: self.action_dim].astype(np.float32)
            if self.state_to_action_scale is not None:
                anchor = anchor / self.state_to_action_scale[: self.action_dim]
            actions = actions + (anchor * self.relative_mask)[None, :]
        if not np.isfinite(actions).all():
            raise RuntimeError("Wall-OSS-0.5 postprocessed actions contain non-finite values")
        return actions
