from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lerobot.configs.policies import PreTrainedConfig

from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
    WallOSS05Config,
    is_raw_wall_oss_05_config_dict,
    load_wall_oss_05_config_from_dir,
)
from evo_rlt.core.utils import postprocess_prefix_tokens

log = logging.getLogger(__name__)

SUPPORTED_VLA_TYPES: tuple[str, ...] = ("pi05", "wall_oss_05")


def is_pi05_policy(vla_policy: Any) -> bool:
    """Return True when ``vla_policy`` exposes PI05's paligemma_with_expert backbone."""
    model = getattr(vla_policy, "model", None)
    return model is not None and hasattr(model, "paligemma_with_expert")


def is_wall_oss_05_policy(vla_policy: Any) -> bool:
    """Return True when ``vla_policy`` is a WallOSS05Policy or exposes its decoder+flow modules."""
    if getattr(vla_policy, "name", None) == "wall_oss_05":
        return True
    if getattr(getattr(vla_policy, "config", None), "type", None) == "wall_oss_05":
        return True
    model = getattr(vla_policy, "model", None)
    return model is not None and hasattr(model, "action_preprocessor") and hasattr(model, "model")


def detect_vla_type(
    pretrained_path: str | Path | None,
    explicit_vla_type: str | None = None,
) -> str:
    """Resolve the VLA backbone type (``pi05`` or ``wall_oss_05``) from override or disk metadata."""
    if explicit_vla_type is not None:
        if explicit_vla_type not in SUPPORTED_VLA_TYPES:
            raise ValueError(
                f"Unsupported vla_type {explicit_vla_type!r}; expected one of {SUPPORTED_VLA_TYPES}."
            )
        return explicit_vla_type

    if pretrained_path:
        path = Path(str(pretrained_path)).expanduser()
        if path.is_dir():
            cfg_file = path / "config.json"
            if cfg_file.is_file():
                try:
                    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    raw = {}
                cfg_type = raw.get("type")
                if cfg_type in SUPPORTED_VLA_TYPES:
                    return str(cfg_type)
                if is_raw_wall_oss_05_config_dict(raw):
                    return "wall_oss_05"

            pre_file = path / "policy_preprocessor.json"
            if pre_file.is_file():
                try:
                    pre = json.loads(pre_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    pre = {}
                for step in pre.get("steps", []):
                    if isinstance(step, dict) and step.get("registry_name") == "wall_oss_05_tokenizer":
                        return "wall_oss_05"

        lowered = str(pretrained_path).lower()
        if "wall-oss-0.5" in lowered or "wall_oss_05" in lowered:
            return "wall_oss_05"

    return "pi05"


def load_pi05_config_from_dir(pretrained_path: str | Path):
    """Load a PI05Config from a directory, stripping the ``type`` polymorphic field for draccus."""
    import draccus
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    config_path = Path(pretrained_path) / "config.json"
    with open(config_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    raw.pop("type", None)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(raw, tmp)
        tmp_path = tmp.name
    try:
        with draccus.config_type("json"):
            return draccus.parse(PI05Config, tmp_path, args=[])
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def tie_pi05_embed_tokens(pi05: Any) -> None:
    """Copy lm_head weight into embed_tokens when the SFT checkpoint only stored lm_head."""
    if not is_pi05_policy(pi05):
        return
    lm = getattr(pi05.model.paligemma_with_expert, "paligemma", None)
    if lm is None or not hasattr(lm, "lm_head") or not hasattr(lm, "model"):
        return
    language_model = getattr(lm.model, "language_model", None)
    embed = getattr(language_model, "embed_tokens", None) if language_model is not None else None
    if embed is not None and lm.lm_head.weight.data_ptr() != embed.weight.data_ptr():
        embed.weight = lm.lm_head.weight


def load_vla_backbone(
    pretrained_path: str | Path,
    *,
    vla_type: str | None = None,
    dtype: str = "bfloat16",
    device: str | None = None,
    revision: str | None = None,
    task_instruction: str = "",
    freeze: bool = True,
):
    """Load either a PI05Policy or a WallOSS05Policy backbone for Evo-RLT."""
    resolved_type = detect_vla_type(pretrained_path, explicit_vla_type=vla_type)
    path_str = str(pretrained_path)

    if resolved_type == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        pi05_cfg = load_pi05_config_from_dir(path_str)
        pi05_cfg.dtype = dtype
        if device is not None:
            pi05_cfg.device = device
        if task_instruction:
            pi05_cfg.task_instruction = task_instruction
        vla = PI05Policy.from_pretrained(
            path_str,
            config=pi05_cfg,
            revision=revision,
            strict=False,
        )
        tie_pi05_embed_tokens(vla)
    elif resolved_type == "wall_oss_05":
        from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy

        path_obj = Path(path_str)
        if path_obj.is_dir():
            wall_cfg = load_wall_oss_05_config_from_dir(path_obj)
        else:
            wall_cfg = PreTrainedConfig.from_pretrained(path_str, revision=revision)
            if not isinstance(wall_cfg, WallOSS05Config):
                raise TypeError(f"Expected WallOSS05Config from {path_str}, got {type(wall_cfg)}")
        wall_cfg.dtype = dtype
        if device is not None:
            wall_cfg.device = device
        vla = WallOSS05Policy.from_pretrained(
            path_str,
            config=wall_cfg,
            revision=revision,
            strict=False,
        )
    else:
        raise ValueError(f"Unsupported VLA backbone type: {resolved_type!r}")

    if freeze:
        for param in vla.parameters():
            param.requires_grad = False
        vla.eval()
    return vla


def compute_vla_num_image_tokens(
    vla_policy: Any,
    *,
    image_resolution: tuple[int, int] = (224, 224),
    num_cameras: int = 0,
) -> int:
    """Compute fixed per-frame visual token count for PI05, or 0 for dynamic Qwen2.5-VL."""
    if is_wall_oss_05_policy(vla_policy):
        return 0
    if not is_pi05_policy(vla_policy):
        return 0
    pwx = vla_policy.model.paligemma_with_expert
    vision_cfg = pwx.paligemma.config.vision_config
    res = getattr(getattr(vla_policy, "config", None), "image_resolution", None) or image_resolution
    cam_features = getattr(getattr(vla_policy, "config", None), "image_features", None)
    n_cams = int(num_cameras) if num_cameras > 0 else len(cam_features or {})
    tokens_per_camera = (int(res[0]) // int(vision_cfg.patch_size)) ** 2
    return tokens_per_camera * n_cams


def _contiguous_true_spans(mask_1d: Tensor) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for idx, flag in enumerate(mask_1d.tolist()):
        if flag and not in_span:
            start = idx
            in_span = True
        elif not flag and in_span:
            spans.append((start, idx))
            in_span = False
    if in_span:
        spans.append((start, len(mask_1d)))
    return spans


def extract_wall_oss_05_visual_tokens(
    prefix_tokens: Tensor,
    prefix_input_ids: Tensor,
    *,
    image_token_id: int,
    active_camera_indices: list[int] | None = None,
) -> Tensor:
    """Extract `<|image_pad|>` visual tokens (all cameras or active subset) from Wall-OSS-0.5 prefix."""
    if prefix_input_ids.shape[0] != prefix_tokens.shape[0]:
        raise ValueError(
            f"Batch size mismatch between prefix_tokens {prefix_tokens.shape} and input_ids {prefix_input_ids.shape}."
        )
    if prefix_input_ids.shape[1] != prefix_tokens.shape[1]:
        raise ValueError(
            f"Sequence length mismatch between prefix_tokens {prefix_tokens.shape} and input_ids {prefix_input_ids.shape}."
        )

    batch_size = prefix_tokens.shape[0]
    img_mask = prefix_input_ids == int(image_token_id)
    selected_rows: list[Tensor] = []

    if active_camera_indices:
        for b in range(batch_size):
            spans = _contiguous_true_spans(img_mask[b])
            row_parts = []
            for cam_idx in active_camera_indices:
                if cam_idx < 0 or cam_idx >= len(spans):
                    raise IndexError(
                        f"active_camera_indices contains {cam_idx}, but sample has {len(spans)} image spans."
                    )
                s, e = spans[cam_idx]
                row_parts.append(prefix_tokens[b, s:e, :])
            selected_rows.append(torch.cat(row_parts, dim=0))
    else:
        for b in range(batch_size):
            selected_rows.append(prefix_tokens[b, img_mask[b], :])

    lengths = [row.shape[0] for row in selected_rows]
    if not lengths or lengths[0] == 0:
        raise RuntimeError("No visual tokens found in Wall-OSS-0.5 prefix_input_ids.")
    if len(set(lengths)) == 1:
        return torch.stack(selected_rows, dim=0)

    # Fallback if dynamic aspect ratios differ across batch rows: pad to max visual length.
    max_len = max(lengths)
    padded = prefix_tokens.new_zeros((batch_size, max_len, prefix_tokens.shape[-1]))
    for b, row in enumerate(selected_rows):
        padded[b, : row.shape[0], :] = row
    return padded


def forward_vla_with_prefix(
    vla_policy: Any,
    batch: dict[str, Tensor],
    *,
    reduction: str = "mean",
) -> tuple[Tensor, dict, Tensor]:
    """Run teacher-forced VLA forward and capture prefix hidden states cleanly."""
    if is_wall_oss_05_policy(vla_policy) and not is_pi05_policy(vla_policy):
        decoder = vla_policy.model.model
        original_forward = decoder.forward
        prefix_hidden: Tensor | None = None

        def patched_decoder_forward(*args, **kwargs):
            nonlocal prefix_hidden
            result = original_forward(*args, **kwargs)
            outputs, _past_kv = result
            if kwargs.get("past_key_values") is None and outputs is not None:
                prefix_ids = getattr(vla_policy.model, "_last_prefix_input_ids", None)
                if prefix_ids is not None and outputs.shape[1] >= prefix_ids.shape[1]:
                    prefix_hidden = outputs[:, : prefix_ids.shape[1], :]
                else:
                    prefix_hidden = outputs
            return result

        decoder.forward = patched_decoder_forward
        try:
            loss, info = vla_policy.forward(batch, reduction=reduction)
        finally:
            decoder.forward = original_forward

        if prefix_hidden is None:
            raise RuntimeError("Wall-OSS-0.5 forward did not produce prefix hidden states")
        return loss, info, prefix_hidden

    target = vla_policy.model.paligemma_with_expert
    original_forward = target.forward
    prefix_hidden = None

    def patched_forward(*args, **kwargs):
        nonlocal prefix_hidden
        result = original_forward(*args, **kwargs)
        outputs, _past_key_values = result
        prefix_output = outputs[0]
        if prefix_output is not None:
            prefix_hidden = prefix_output
        return result

    target.forward = patched_forward
    try:
        loss, info = vla_policy.forward(batch, reduction=reduction)
    finally:
        target.forward = original_forward

    if prefix_hidden is None:
        raise RuntimeError("PI05 forward did not produce prefix hidden states")
    return loss, info, prefix_hidden


def postprocess_vla_prefix_tokens(
    vla_policy: Any,
    prefix_tokens: Tensor,
    *,
    image_only: bool,
    num_image_tokens: int,
    pool_size: int,
    num_per_camera: int = 0,
    active_camera_indices: list[int] | None = None,
) -> Tensor:
    """Apply visual-token slicing and pooling uniformly across PI05 and Wall-OSS-0.5."""
    tokens = prefix_tokens.to(dtype=torch.float32)
    if (
        is_wall_oss_05_policy(vla_policy)
        and not is_pi05_policy(vla_policy)
        and (image_only or active_camera_indices)
    ):
        prefix_ids = getattr(vla_policy.model, "_last_prefix_input_ids", None)
        if prefix_ids is None:
            raise RuntimeError("Wall-OSS-0.5 visual-only prefix processing requires _last_prefix_input_ids")
        visual = extract_wall_oss_05_visual_tokens(
            tokens,
            prefix_ids,
            image_token_id=int(vla_policy.model.config.image_token_id),
            active_camera_indices=active_camera_indices,
        )
        return postprocess_prefix_tokens(
            visual,
            image_only=False,
            num_image_tokens=0,
            pool_size=pool_size,
        )

    return postprocess_prefix_tokens(
        tokens,
        image_only=image_only,
        num_image_tokens=num_image_tokens,
        pool_size=pool_size,
        num_per_camera=num_per_camera,
        active_camera_indices=active_camera_indices,
    )
