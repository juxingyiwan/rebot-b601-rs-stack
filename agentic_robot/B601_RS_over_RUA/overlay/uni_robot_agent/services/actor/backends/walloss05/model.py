"""Standalone inference-only PyTorch implementation of Wall-OSS-0.5.

Implements the Qwen2.5-VL vision encoder, dual-expert MoE decoder, and
sinusoidal flow-matching action head without external training or robotics
library dependencies. Architecture derived from X-Square-Robot/wall-x and
Qwen2.5-VL.
"""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any

from safetensors.torch import load_file
import torch
from torch import Tensor, nn
import torch.nn.functional as functional

ACTION_DIM_PAD = 26


def _apply_qwen_rotary(
    query: Tensor,
    key: Tensor,
    cosine: Tensor,
    sine: Tensor,
    mrope_section: list[int],
) -> tuple[Tensor, Tensor]:
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_mod

    if cosine.ndim == 4 and hasattr(qwen_mod, "apply_multimodal_rotary_pos_emb"):
        return qwen_mod.apply_multimodal_rotary_pos_emb(
            query, key, cosine, sine, mrope_section, unsqueeze_dim=1
        )
    if hasattr(qwen_mod, "apply_rotary_pos_emb"):
        return qwen_mod.apply_rotary_pos_emb(query, key, cosine, sine, unsqueeze_dim=1)
    raise RuntimeError("Incompatible transformers Qwen2.5-VL rotary embedding helpers")


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        dtype = hidden_states.dtype
        normalized = hidden_states.float()
        normalized = normalized * torch.rsqrt(
            normalized.square().mean(dim=-1, keepdim=True) + self.variance_epsilon
        )
        return (self.weight * normalized).to(dtype)


class _SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, *, bias: bool = False) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(functional.silu(gate) * up)


class _SparseMLP(nn.Module):
    def __init__(self, experts: list[dict[str, Any]], dim_inputs: list[int]) -> None:
        super().__init__()
        self.dim_inputs = dim_inputs
        self.experts = nn.ModuleList(
            [
                _SwiGLUMLP(int(expert["hidden_size"]), int(expert["intermediate_size"]), bias=False)
                for expert in experts
            ]
        )

    def forward(self, hidden_states: Tensor, token_types: Tensor) -> Tensor:
        output = torch.zeros_like(hidden_states)
        for expert_index, (expert, width) in enumerate(zip(self.experts, self.dim_inputs, strict=True)):
            mask = token_types == expert_index
            if mask.any():
                output[mask, :width] = expert(hidden_states[mask, :width])
        return output


class _JointAttention(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        text_config = config.text_config
        self.hidden_size = int(text_config.hidden_size)
        self.num_heads = int(text_config.num_attention_heads)
        self.num_key_value_heads = int(text_config.num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.dim_inputs = [int(width) for width in config.dim_inputs]
        qkv_width = (self.num_heads + 2 * self.num_key_value_heads) * self.head_dim
        self.qkv_proj_experts = nn.ModuleList(
            [nn.Linear(width, qkv_width, bias=True) for width in self.dim_inputs]
        )
        self.o_proj_experts = nn.ModuleList(
            [nn.Linear(self.hidden_size, width, bias=False) for width in self.dim_inputs]
        )
        rope = getattr(text_config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
        if rope is None:
            raise ValueError("Wall-OSS-0.5 requires multimodal rotary embedding parameters")
        self.mrope_section = list(rope["mrope_section"])

    def forward(
        self,
        hidden_states: Tensor,
        token_types: Tensor,
        attention_mask: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import repeat_kv

        batch_size, sequence_length, _ = hidden_states.shape
        query = hidden_states.new_zeros(batch_size, sequence_length, self.num_heads, self.head_dim)
        key = hidden_states.new_zeros(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
        value = torch.zeros_like(key)

        for expert_index, (projection, width) in enumerate(
            zip(self.qkv_proj_experts, self.dim_inputs, strict=True)
        ):
            mask = token_types == expert_index
            if not mask.any():
                continue
            projected = projection(hidden_states[mask, :width].to(projection.weight.dtype))
            projected = projected.view(-1, self.num_heads + 2 * self.num_key_value_heads, self.head_dim)
            query[mask] = projected[:, : self.num_heads]
            key[mask] = projected[:, self.num_heads : self.num_heads + self.num_key_value_heads]
            value[mask] = projected[:, self.num_heads + self.num_key_value_heads :]

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        cosine, sine = position_embeddings
        query, key = _apply_qwen_rotary(query, key, cosine, sine, self.mrope_section)
        proj_dtype = self.qkv_proj_experts[0].weight.dtype
        query = query.to(proj_dtype)
        key = key.to(proj_dtype)
        value = value.to(proj_dtype)
        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        present = (key, value)
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)

        attended = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask[:, None],
            dropout_p=0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, sequence_length, self.hidden_size)
        output = torch.zeros_like(hidden_states)
        for expert_index, (projection, width) in enumerate(
            zip(self.o_proj_experts, self.dim_inputs, strict=True)
        ):
            mask = token_types == expert_index
            if mask.any():
                output[mask, :width] = projection(attended[mask].to(projection.weight.dtype))
        return output, present


class _DecoderLayer(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        widths = [int(width) for width in config.dim_inputs]
        eps = float(config.text_config.rms_norm_eps)
        self.input_layernorms = nn.ModuleList([_RMSNorm(width, eps) for width in widths])
        self.post_attention_layernorms = nn.ModuleList([_RMSNorm(width, eps) for width in widths])
        self.self_attn = _JointAttention(config)
        self.moe = _SparseMLP(config.experts, widths)
        self.dim_inputs = widths

    def _normalize(self, hidden_states: Tensor, token_types: Tensor, norms: nn.ModuleList) -> Tensor:
        output = torch.zeros_like(hidden_states)
        for expert_index, (norm, width) in enumerate(zip(norms, self.dim_inputs, strict=True)):
            mask = token_types == expert_index
            if mask.any():
                output[mask, :width] = norm(hidden_states[mask, :width])
        return output

    def forward(
        self,
        hidden_states: Tensor,
        token_types: Tensor,
        attention_mask: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        past_key_value: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        normalized = self._normalize(hidden_states, token_types, self.input_layernorms)
        attended, present = self.self_attn(
            normalized, token_types, attention_mask, position_embeddings, past_key_value
        )
        hidden_states = hidden_states + attended
        normalized = self._normalize(hidden_states, token_types, self.post_attention_layernorms)
        return hidden_states + self.moe(normalized, token_types), present


class _Decoder(nn.Module):
    def __init__(self, config: Any) -> None:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding

        super().__init__()
        text_config = config.text_config
        self.embed_tokens = nn.Embedding(
            int(text_config.vocab_size),
            int(text_config.hidden_size),
            text_config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            [_DecoderLayer(config) for _ in range(int(text_config.num_hidden_layers))]
        )
        self.norms = nn.ModuleList(
            [_RMSNorm(int(width), float(text_config.rms_norm_eps)) for width in config.dim_inputs]
        )
        self.rotary_emb = Qwen2_5_VLRotaryEmbedding(text_config)
        self.dim_inputs = [int(width) for width in config.dim_inputs]

    def forward(
        self,
        inputs_embeds: Tensor,
        token_types: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
        *,
        past_key_values: tuple[tuple[Tensor, Tensor], ...] | None = None,
        use_cache: bool = False,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[tuple[Tensor, Tensor], ...] | None]:
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        cache: list[tuple[Tensor, Tensor]] = []
        for index, layer in enumerate(self.layers):
            hidden_states, present = layer(
                hidden_states,
                token_types,
                attention_mask,
                position_embeddings,
                past_key_values[index] if past_key_values is not None else None,
            )
            if use_cache:
                cache.append(present)
        output = torch.zeros_like(hidden_states)
        for expert_index, (norm, width) in enumerate(zip(self.norms, self.dim_inputs, strict=True)):
            mask = token_types == expert_index
            if mask.any():
                output[mask, :width] = norm(hidden_states[mask, :width])
        return output, tuple(cache) if use_cache else None


class _SinusoidalEmbedding(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, timesteps: Tensor) -> Tensor:
        half_size = self.hidden_size // 2
        exponent = math.log(10000) / (half_size - 1)
        frequencies = torch.exp(
            torch.arange(half_size, device=timesteps.device, dtype=torch.float32) * -exponent
        )
        angles = timesteps.float()[:, None] * frequencies[None]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class _ActionHead(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.action_dim = ACTION_DIM_PAD
        self.action_hidden_size = int(config.action_hidden_size)
        self.hidden_size = int(config.text_config.hidden_size)
        self.s = float(config.noise_scheduler.get("s", 0.999))
        self.time_shift = float(config.noise_scheduler.get("time_shift", 1.0))
        self.time_embed = _SinusoidalEmbedding(self.action_hidden_size)
        self.w1 = nn.Linear(2 * self.action_dim, self.action_hidden_size, bias=False)
        self.w2 = nn.Linear(2 * self.action_hidden_size, self.action_hidden_size, bias=False)
        self.w3 = nn.Linear(self.action_hidden_size, self.action_hidden_size, bias=False)
        self.action_proj_back = nn.Linear(self.action_hidden_size, self.action_dim, bias=False)

    def inference_times(self, steps: int, device: torch.device) -> Tensor:
        times = torch.linspace(0, 1, steps + 1, device=device, dtype=torch.float32)
        if self.time_shift != 1:
            times = self.time_shift * times / (1 + (self.time_shift - 1) * times)
        return times * self.s

    def embed(self, timesteps: Tensor, actions: Tensor, dof_mask: Tensor) -> Tensor:
        action_input = torch.cat((actions.float(), dof_mask.float()), dim=-1)
        action_embedding = self.w1(action_input.to(self.w1.weight.dtype))
        time_embedding = self.time_embed(timesteps).to(self.w2.weight.dtype)
        time_embedding = time_embedding[:, None].expand(-1, actions.shape[1], -1)
        hidden = self.w2(torch.cat((action_embedding, time_embedding), dim=-1))
        hidden = self.w3(functional.silu(hidden))
        return functional.pad(hidden, (0, self.hidden_size - self.action_hidden_size))


class WallOSS05InferenceModel(nn.Module):
    """Inference-only Wall-OSS-0.5 flow-matching VLA model."""

    def __init__(self, vlm_config: Any, *, inference_padding: str = "original") -> None:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        super().__init__()
        self.config = vlm_config
        self.inference_padding = inference_padding
        self.visual = Qwen2_5_VisionTransformerPretrainedModel(vlm_config.vision_config)
        vision_width = int(vlm_config.vision_config.hidden_size)
        vision_intermediate = int(vlm_config.vision_config.intermediate_size)
        for block in self.visual.blocks:
            block.norm1 = _RMSNorm(vision_width, eps=1e-6)
            block.norm2 = _RMSNorm(vision_width, eps=1e-6)
            block.mlp = _SwiGLUMLP(vision_width, vision_intermediate, bias=True)
        self.visual.merger.ln_q = _RMSNorm(vision_width, eps=1e-6)
        self.model = _Decoder(vlm_config)
        self.action_preprocessor = _ActionHead(vlm_config)
        self.action_token_id = int(vlm_config.action_token_id)
        self.lm_head = nn.Linear(
            int(vlm_config.text_config.hidden_size),
            int(vlm_config.text_config.vocab_size),
            bias=False,
        )
        self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _causal_mask(attention_mask: Tensor) -> Tensor:
        length = attention_mask.shape[-1]
        causal = torch.ones(length, length, device=attention_mask.device, dtype=torch.bool).tril()
        return causal[None] & attention_mask[:, :, None].bool() & attention_mask[:, None, :].bool()

    def _position_ids(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        image_grid_thw: Tensor | None,
    ) -> Tensor:
        if image_grid_thw is None:
            positions = attention_mask.long().cumsum(-1) - 1
            positions.masked_fill_(attention_mask == 0, 1)
            return positions[None].expand(3, -1, -1)

        merge_size = int(self.config.vision_config.spatial_merge_size)
        vision_start_id = int(self.config.vision_start_token_id)
        image_token_id = int(self.config.image_token_id)
        position_ids = torch.ones(3, *input_ids.shape, device=input_ids.device, dtype=input_ids.dtype)
        image_index = 0
        for batch_index, ids in enumerate(input_ids):
            active = attention_mask[batch_index].bool()
            active_ids = ids[active]
            vision_starts = torch.where(active_ids == vision_start_id)[0]
            image_count = int((active_ids[vision_starts + 1] == image_token_id).sum())
            token_list = active_ids.tolist()
            start = 0
            chunks: list[Tensor] = []
            for _ in range(image_count):
                end = token_list.index(image_token_id, start)
                temporal, height, width = image_grid_thw[image_index].tolist()
                image_index += 1
                grid_h, grid_w = height // merge_size, width // merge_size
                text_len = end - start
                offset = chunks[-1].max() + 1 if chunks else 0
                chunks.append(torch.arange(text_len, device=input_ids.device)[None].expand(3, -1) + offset)
                t_idx = torch.arange(temporal, device=input_ids.device)[:, None].expand(-1, grid_h * grid_w).flatten()
                h_idx = torch.arange(grid_h, device=input_ids.device)[None, :, None].expand(temporal, -1, grid_w).flatten()
                w_idx = torch.arange(grid_w, device=input_ids.device)[None, None, :].expand(temporal, grid_h, -1).flatten()
                chunks.append(torch.stack((t_idx, h_idx, w_idx)) + text_len + offset)
                start = end + temporal * grid_h * grid_w
            if start < len(token_list):
                offset = chunks[-1].max() + 1 if chunks else 0
                chunks.append(
                    torch.arange(len(token_list) - start, device=input_ids.device)[None].expand(3, -1) + offset
                )
            position_ids[:, batch_index, active] = torch.cat(chunks, dim=1)
        return position_ids

    def _input_embeddings(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None,
        image_grid_thw: Tensor | None,
    ) -> Tensor:
        embeddings = self.model.embed_tokens(input_ids)
        if pixel_values is None:
            return embeddings
        vision_output = self.visual(pixel_values.to(self.visual.dtype), grid_thw=image_grid_thw)
        image_embeddings = vision_output.pooler_output.to(embeddings)
        image_mask = (input_ids == int(self.config.image_token_id)).unsqueeze(-1)
        if int(image_mask.sum()) != image_embeddings.shape[0]:
            raise ValueError(
                f"Image token/features mismatch: {int(image_mask.sum())} vs {image_embeddings.shape[0]}"
            )
        return embeddings.masked_scatter(image_mask.expand_as(embeddings), image_embeddings)

    @torch.inference_mode()
    def generate_flow_action(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor | None,
        image_grid_thw: Tensor | None,
        moe_token_types: Tensor,
        dof_mask: Tensor,
        action_horizon: int,
        num_inference_timesteps: int,
        noise: Tensor | None = None,
    ) -> Tensor:
        batch_size = input_ids.shape[0]
        if noise is None:
            noisy_actions = torch.randn(
                batch_size, action_horizon, ACTION_DIM_PAD, device=input_ids.device, dtype=torch.float32
            )
        else:
            noisy_actions = noise.to(input_ids.device, dtype=torch.float32).clone()

        times = self.action_preprocessor.inference_times(num_inference_timesteps, input_ids.device)
        prefix_length = input_ids.shape[1] - action_horizon
        if (
            prefix_length < 1
            or (input_ids[:, :prefix_length] == self.action_token_id).any()
            or not (input_ids[:, prefix_length:] == self.action_token_id).all()
        ):
            raise ValueError("Flow inputs must end with exactly action_horizon contiguous action tokens")

        embeddings = self._input_embeddings(input_ids, pixel_values, image_grid_thw)
        positions = self._position_ids(input_ids, attention_mask, image_grid_thw)
        causal_mask = self._causal_mask(attention_mask)
        position_embeddings = self.model.rotary_emb(embeddings, positions)
        _, prefix_cache = self.model(
            embeddings[:, :prefix_length],
            moe_token_types[:, :prefix_length].long(),
            causal_mask[:, :prefix_length, :prefix_length],
            positions[:, :, :prefix_length],
            use_cache=True,
            position_embeddings=tuple(value[..., :prefix_length, :] for value in position_embeddings),
        )
        prefix_cache = tuple((k.detach(), v.detach()) for k, v in prefix_cache)

        dof_mask_f = dof_mask.to(device=noisy_actions.device, dtype=torch.float32)
        padding_velocity: Tensor | None = None
        if self.inference_padding == "zero" and not bool((dof_mask_f > 0).all()):
            padding_velocity = -noisy_actions.detach()

        suffix_types = moe_token_types[:, prefix_length:].long()
        suffix_mask = causal_mask[:, prefix_length:]
        suffix_pos = positions[:, :, prefix_length:]
        suffix_rope = tuple(value[..., prefix_length:, :] for value in position_embeddings)
        embeddings_dtype = embeddings.dtype

        for index in range(num_inference_timesteps):
            cur_timestep = times[index].expand(batch_size)
            action_embeddings = self.action_preprocessor.embed(cur_timestep, noisy_actions, dof_mask_f)
            hidden_states, _ = self.model(
                action_embeddings.to(embeddings_dtype),
                suffix_types,
                suffix_mask,
                suffix_pos,
                past_key_values=prefix_cache,
                position_embeddings=suffix_rope,
            )
            action_hidden = hidden_states[..., : self.config.action_hidden_size]
            velocity = self.action_preprocessor.action_proj_back(action_hidden.float())
            velocity = velocity.view(batch_size, action_horizon, ACTION_DIM_PAD)
            if padding_velocity is not None:
                velocity = velocity * dof_mask_f + padding_velocity * (1.0 - dof_mask_f)
            noisy_actions = noisy_actions + (times[index + 1] - times[index]) * velocity

        return noisy_actions


def load_walloss05_model(
    checkpoint_dir: Path,
    checkpoint_meta: dict[str, Any],
    *,
    device: str,
    dtype_name: str,
    attn_implementation: str = "sdpa",
) -> tuple[WallOSS05InferenceModel, dict[str, Any]]:
    """Construct and strictly load a Wall-OSS-0.5 checkpoint on the target device."""
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig

    raw_vlm = checkpoint_meta.get("vlm_config")
    if not isinstance(raw_vlm, dict):
        raise ValueError("Wall-OSS-0.5 config.json is missing vlm_config")
    vlm_dict = deepcopy(raw_vlm)
    vlm_dict["_attn_implementation"] = attn_implementation
    if isinstance(vlm_dict.get("vision_config"), dict):
        vlm_dict["vision_config"]["_attn_implementation"] = attn_implementation
    vlm_config = Qwen2_5_VLConfig.from_dict(vlm_dict)
    vlm_config._attn_implementation = attn_implementation
    vlm_config.vision_config._attn_implementation = attn_implementation
    vlm_config.text_config._attn_implementation = attn_implementation

    torch_dtype = getattr(torch, dtype_name)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch_dtype)
        model = WallOSS05InferenceModel(
            vlm_config,
            inference_padding=str(checkpoint_meta.get("inference_padding", "original")),
        )
    finally:
        torch.set_default_dtype(prev_dtype)

    model.action_preprocessor.float()
    for module in model.model.modules():
        if isinstance(module, _RMSNorm):
            module.float()

    weights = load_file(str(checkpoint_dir / "model.safetensors"), device="cpu")
    normalized: dict[str, Tensor] = {}
    for key, tensor in weights.items():
        stripped = key[6:] if key.startswith("model.") else key
        normalized[stripped] = tensor

    incompatible = model.load_state_dict(normalized, strict=False)
    missing = set(incompatible.missing_keys)
    permitted_tied = {"model.embed_tokens.weight"}
    if incompatible.unexpected_keys or (missing - permitted_tied):
        raise RuntimeError(
            f"Wall-OSS-0.5 weights mismatch: missing={sorted(missing)}, "
            f"unexpected={sorted(incompatible.unexpected_keys)}"
        )
    if missing:
        if "lm_head.weight" not in normalized:
            raise RuntimeError("Missing tied embedding source lm_head.weight")
        model.model.embed_tokens.weight = model.lm_head.weight
    else:
        model.lm_head.weight = model.model.embed_tokens.weight

    loaded_keys = len(normalized)
    del normalized, weights
    model.eval().to(device)
    return model, {
        "loaded_keys": loaded_keys,
        "tied_embed_tokens": bool(missing),
        "attn_implementation": attn_implementation,
        "dtype": dtype_name,
    }
