from __future__ import annotations

import copy
import json
import logging
import math
import os
import shutil
import struct
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as functional
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import CONFIG_NAME
from safetensors.torch import load_file as load_safetensors_file
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy, T
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.utils import log_model_loading_keys
from lerobot.utils.constants import ACTION

from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
    WallOSS05Config,
    adapt_wall_oss_05_raw_config,
    load_wall_oss_05_config_from_dir,
)
from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
    WALL_OSS_ACTION_TOKEN,
    WALL_OSS_IMAGE_TOKEN,
    WALL_OSS_LAZY_TOKENIZER,
    WALL_OSS_PREDICT_ACTIONS,
    WALL_OSS_PROPRIO_TOKEN,
    _load_qwen_processor,
    _require_single_text_output,
    _split_hub_reference,
)
from evo_rlt.adapters.lerobot.policies.wall_oss_05.rtc_wall_oss_05 import (
    LatencyBudget,
    build_model_space_rtc_condition,
    elapsed_steps,
    guided_velocity,
    merge_delay,
)

if TYPE_CHECKING:
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLProcessor

log = logging.getLogger(__name__)

_ACTION_TOKEN = WALL_OSS_ACTION_TOKEN
_IMAGE_TOKEN = WALL_OSS_IMAGE_TOKEN
_PROPRIO_TOKEN = WALL_OSS_PROPRIO_TOKEN
_TOKENIZER_ASSET_FILES = (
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
    raise RuntimeError("Incompatible transformers Qwen2.5-VL rotary embedding helpers.")


@dataclass
class WallOSS05Output:
    loss: Tensor | None = None
    flow_loss: Tensor | None = None
    text_loss: Tensor | None = None


class WallOSS05RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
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


class WallOSS05MLP(nn.Module):
    """Fused SwiGLU projection matching the released checkpoint layout."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(functional.silu(gate) * up)


class WallOSS05VisionMLP(nn.Module):
    """Fused form of the Transformers vision MLP used by the checkpoint."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=True)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(functional.silu(gate) * up)


class WallOSS05SparseMLP(nn.Module):
    def __init__(self, experts: list[dict[str, Any]], dim_inputs: list[int], hidden_size: int):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.hidden_size = hidden_size
        self.experts = nn.ModuleList(
            [
                WallOSS05MLP(
                    hidden_size=int(expert["hidden_size"]),
                    intermediate_size=int(expert["intermediate_size"]),
                )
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


class WallOSS05JointAttention(nn.Module):
    """Qwen2.5 multimodal attention with one input/output projection per expert."""

    def __init__(self, config: Qwen2_5_VLConfig, layer_index: int):
        super().__init__()
        del layer_index
        text_config = config.text_config
        self.hidden_size = int(text_config.hidden_size)
        self.num_heads = int(text_config.num_attention_heads)
        self.num_key_value_heads = int(text_config.num_key_value_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.attention_dropout = float(text_config.attention_dropout)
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
            raise ValueError("Wall-OSS-0.5 requires multimodal rotary embedding parameters.")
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
        projection_dtype = self.qkv_proj_experts[0].weight.dtype
        query = query.to(projection_dtype)
        key = key.to(projection_dtype)
        value = value.to(projection_dtype)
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
            dropout_p=self.attention_dropout if self.training else 0.0,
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


class WallOSS05DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig, layer_index: int):
        super().__init__()
        text_config = config.text_config
        widths = [int(width) for width in config.dim_inputs]
        self.input_layernorms = nn.ModuleList(
            [WallOSS05RMSNorm(width, float(text_config.rms_norm_eps)) for width in widths]
        )
        self.post_attention_layernorms = nn.ModuleList(
            [WallOSS05RMSNorm(width, float(text_config.rms_norm_eps)) for width in widths]
        )
        self.self_attn = WallOSS05JointAttention(config, layer_index)
        self.moe = WallOSS05SparseMLP(config.experts, widths, int(text_config.hidden_size))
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


class WallOSS05Decoder(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding

        super().__init__()
        text_config = config.text_config
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(
            int(text_config.vocab_size),
            int(text_config.hidden_size),
            text_config.pad_token_id,
        )
        self.layers = nn.ModuleList(
            [
                WallOSS05DecoderLayer(config, layer_index)
                for layer_index in range(int(text_config.num_hidden_layers))
            ]
        )
        self.norms = nn.ModuleList(
            [WallOSS05RMSNorm(int(width), float(text_config.rms_norm_eps)) for width in config.dim_inputs]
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
        cache = []
        use_ckpt = (
            self.gradient_checkpointing
            and self.training
            and not use_cache
            and past_key_values is None
            and torch.is_grad_enabled()
        )
        for index, layer in enumerate(self.layers):
            if use_ckpt:
                hidden_states, present = torch_checkpoint(
                    layer,
                    hidden_states,
                    token_types,
                    attention_mask,
                    position_embeddings,
                    None,
                    use_reentrant=False,
                )
            else:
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


class WallOSS05SinusoidalEmbedding(nn.Module):
    def __init__(self, hidden_size: int):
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


class WallOSS05ActionProcessor(nn.Module):
    def __init__(self, config: Qwen2_5_VLConfig):
        super().__init__()
        self.action_dim = 26
        self.action_hidden_size = int(config.action_hidden_size)
        self.hidden_size = int(config.text_config.hidden_size)
        self.s = float(config.noise_scheduler.get("s", 0.999))
        self.time_shift = float(config.noise_scheduler.get("time_shift", 1.0))
        self.time_embed = WallOSS05SinusoidalEmbedding(self.action_hidden_size)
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

    def noisy_training_input(
        self, actions: Tensor, sample_time: Tensor, dof_mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        actions = actions.float()
        noise = torch.randn_like(actions)
        expanded_time = sample_time[:, None, None]
        noisy_actions = (1 - expanded_time) * noise + expanded_time * actions
        return self.embed(sample_time, noisy_actions, dof_mask), noisy_actions, noise


class WallOSS05Model(nn.Module):
    def __init__(
        self,
        config: Qwen2_5_VLConfig,
        processor: Qwen2_5_VLProcessor | None = None,
        rtc_processor: RTCProcessor | None = None,
        inference_padding: str = "original",
        rtc_guidance_mode: str = "lerobot",
    ):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
            Qwen2_5_VisionTransformerPretrainedModel,
        )

        super().__init__()
        self.config = config
        self.rtc_processor = rtc_processor
        self.inference_padding = inference_padding
        self.rtc_guidance_mode = rtc_guidance_mode
        self.visual = Qwen2_5_VisionTransformerPretrainedModel(config.vision_config)
        vision_width = int(config.vision_config.hidden_size)
        for block in self.visual.blocks:
            block.norm1 = WallOSS05RMSNorm(vision_width, eps=1e-6)
            block.norm2 = WallOSS05RMSNorm(vision_width, eps=1e-6)
            block.mlp = WallOSS05VisionMLP(
                vision_width,
                int(config.vision_config.intermediate_size),
            )
        self.visual.merger.ln_q = WallOSS05RMSNorm(vision_width, eps=1e-6)
        self.model = WallOSS05Decoder(config)
        self.action_preprocessor = WallOSS05ActionProcessor(config)
        if processor is None and not hasattr(config, "action_token_id"):
            raise ValueError(
                "Wall-OSS-0.5 requires the native LeRobot or adapted config with action_token_id."
            )
        self.action_token_id = (
            processor.tokenizer.convert_tokens_to_ids(_ACTION_TOKEN)
            if processor is not None
            else int(config.action_token_id)
        )
        self.eos_token_id = (
            getattr(processor.tokenizer, "eos_token_id", config.text_config.eos_token_id)
            if processor is not None
            else config.text_config.eos_token_id
        )
        self.pad_token_id = (
            getattr(processor.tokenizer, "pad_token_id", config.text_config.pad_token_id)
            if processor is not None
            else config.text_config.pad_token_id
        )
        self.lm_head = nn.Linear(
            int(config.text_config.hidden_size),
            int(config.text_config.vocab_size),
            bias=False,
        )
        self._last_prefix_input_ids: Tensor | None = None
        self.tie_weights()

    def tie_weights(self) -> None:
        """Tie the text head to the checkpoint's Qwen token embeddings."""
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
        position_ids = torch.ones(3, *input_ids.shape, device=input_ids.device, dtype=input_ids.dtype)
        image_index = 0
        for batch_index, ids in enumerate(input_ids):
            active = attention_mask[batch_index].bool()
            active_ids = ids[active]
            vision_starts = torch.where(active_ids == int(self.config.vision_start_token_id))[0]
            image_count = int((active_ids[vision_starts + 1] == int(self.config.image_token_id)).sum())
            token_list = active_ids.tolist()
            start = 0
            chunks: list[Tensor] = []
            for _ in range(image_count):
                end = token_list.index(int(self.config.image_token_id), start)
                temporal, height, width = image_grid_thw[image_index].tolist()
                image_index += 1
                grid_height, grid_width = height // merge_size, width // merge_size
                text_length = end - start
                offset = chunks[-1].max() + 1 if chunks else 0
                chunks.append(torch.arange(text_length, device=input_ids.device)[None].expand(3, -1) + offset)
                temporal_index = torch.arange(temporal, device=input_ids.device)[:, None]
                temporal_index = temporal_index.expand(-1, grid_height * grid_width).flatten()
                height_index = (
                    torch.arange(grid_height, device=input_ids.device)[None, :, None]
                    .expand(temporal, -1, grid_width)
                    .flatten()
                )
                width_index = (
                    torch.arange(grid_width, device=input_ids.device)[None, None, :]
                    .expand(temporal, grid_height, -1)
                    .flatten()
                )
                chunks.append(torch.stack((temporal_index, height_index, width_index)) + text_length + offset)
                start = end + temporal * grid_height * grid_width
            if start < len(token_list):
                offset = chunks[-1].max() + 1 if chunks else 0
                chunks.append(
                    torch.arange(len(token_list) - start, device=input_ids.device)[None].expand(3, -1)
                    + offset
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
        expected = int(image_mask.sum())
        if expected != image_embeddings.shape[0]:
            raise ValueError(
                f"Image token/features mismatch: {expected} tokens and {image_embeddings.shape[0]} features."
            )
        return embeddings.masked_scatter(image_mask.expand_as(embeddings), image_embeddings)

    def _hidden_states(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor | None,
        image_grid_thw: Tensor | None,
        moe_token_types: Tensor,
        action_embeddings: Tensor | None,
    ) -> Tensor:
        embeddings = self._input_embeddings(input_ids, pixel_values, image_grid_thw)
        action_mask = input_ids == self.action_token_id
        if action_mask.any():
            if action_embeddings is None:
                raise ValueError("Action-token inputs require action embeddings.")
            expected = int(action_mask.sum())
            available = action_embeddings.numel() // action_embeddings.shape[-1]
            if expected != available:
                raise ValueError(
                    f"Action token/embedding mismatch: {expected} tokens and {available} embeddings."
                )
            embeddings = embeddings.masked_scatter(
                action_mask.unsqueeze(-1).expand_as(embeddings),
                action_embeddings.to(embeddings.dtype),
            )
        return self._decode_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            moe_token_types=moe_token_types,
            embeddings=embeddings,
        )

    def _decode_embeddings(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        image_grid_thw: Tensor | None,
        moe_token_types: Tensor,
        embeddings: Tensor,
    ) -> Tensor:
        position_ids = self._position_ids(input_ids, attention_mask, image_grid_thw)
        hidden_states, _ = self.model(
            embeddings,
            moe_token_types.long(),
            self._causal_mask(attention_mask),
            position_ids,
        )
        return hidden_states

    @staticmethod
    def _sample_text_token(logits: Tensor, temperature: float, top_p: float) -> Tensor:
        if temperature <= 0:
            return logits.argmax(dim=-1)
        probabilities = functional.softmax(logits / temperature, dim=-1)
        if top_p < 1:
            sorted_probabilities, sorted_indices = probabilities.sort(dim=-1, descending=True)
            remove = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities > top_p
            sorted_probabilities = sorted_probabilities.masked_fill(remove, 0)
            sorted_probabilities /= sorted_probabilities.sum(dim=-1, keepdim=True)
            sampled = torch.multinomial(sorted_probabilities, num_samples=1)
            return sorted_indices.gather(-1, sampled).squeeze(-1)
        return torch.multinomial(probabilities, num_samples=1).squeeze(-1)

    @torch.no_grad()
    def generate_text(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        max_new_tokens: int = 100,
        min_new_tokens: int = 0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        **_: Any,
    ) -> Tensor:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")
        if min_new_tokens < 0 or min_new_tokens > max_new_tokens:
            raise ValueError("min_new_tokens must be in [0, max_new_tokens].")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")

        if eos_token_id is None:
            eos_token_id = self.eos_token_id
        pad_token_id = self.pad_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id

        token_types = torch.zeros_like(input_ids)
        embeddings = self._input_embeddings(input_ids, pixel_values, image_grid_thw)
        generated: list[Tensor] = []
        finished = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.bool)

        for step in range(max_new_tokens):
            hidden_states = self._decode_embeddings(
                input_ids=input_ids,
                attention_mask=attention_mask,
                image_grid_thw=image_grid_thw,
                moe_token_types=token_types,
                embeddings=embeddings,
            )
            logits = self.lm_head(hidden_states[:, -1, : self.lm_head.in_features]).float()
            if eos_token_id is not None and step < min_new_tokens:
                logits[:, eos_token_id] = -torch.inf
            next_token = self._sample_text_token(logits, temperature, top_p)
            if finished.any():
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, int(pad_token_id)),
                    next_token,
                )
            generated.append(next_token)

            if eos_token_id is not None:
                finished |= next_token == eos_token_id
                if finished.all():
                    break

            input_ids = torch.cat((input_ids, next_token[:, None]), dim=-1)
            attention_mask = torch.cat((attention_mask, torch.ones_like(next_token[:, None])), dim=-1)
            token_types = torch.cat((token_types, torch.zeros_like(next_token[:, None])), dim=-1)
            next_embedding = self.model.embed_tokens(next_token[:, None])
            embeddings = torch.cat((embeddings, next_embedding), dim=1)

        return torch.stack(generated, dim=1)

    def _text_cross_entropy(self, hidden_states: Tensor, labels: Tensor) -> Tensor | None:
        if labels.shape != hidden_states.shape[:2]:
            raise ValueError(
                f"Text labels must match input sequence shape {tuple(hidden_states.shape[:2])}, "
                f"got {tuple(labels.shape)}."
            )
        shifted_labels = labels[:, 1:].contiguous()
        loss_mask = shifted_labels != -100
        if not loss_mask.any():
            return None
        shifted_hidden = hidden_states[:, :-1, : self.lm_head.in_features]
        logits = self.lm_head(shifted_hidden[loss_mask]).float()
        return functional.cross_entropy(logits, shifted_labels[loss_mask].to(logits.device))

    def forward(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        moe_token_types: Tensor,
        action_chunk: Tensor | None = None,
        dof_mask: Tensor | None = None,
        sample_time: Tensor | None = None,
        flow_loss_mask: Tensor | None = None,
        text_labels: Tensor | None = None,
        reduction: str = "mean",
        **_: Any,
    ) -> WallOSS05Output:
        action_token_mask = input_ids == self.action_token_id
        action_rows = action_token_mask.any(dim=-1)
        action_embeddings = None
        flow_inputs = None
        if action_rows.any():
            if action_chunk is None or dof_mask is None or sample_time is None:
                raise ValueError("Action-token inputs require actions, dof_mask, and sample_time.")
            token_counts = action_token_mask.sum(dim=-1)
            expected_horizon = action_chunk.shape[1]
            if not torch.equal(
                token_counts[action_rows],
                torch.full_like(token_counts[action_rows], expected_horizon),
            ):
                raise ValueError(
                    "Each action-supervised row must contain exactly one action token per horizon step."
                )
            prefix_length = input_ids.shape[1] - expected_horizon
            if prefix_length >= 1:
                self._last_prefix_input_ids = input_ids[:, :prefix_length].detach()
            active_action_chunk = action_chunk[action_rows]
            active_dof_mask = dof_mask[action_rows]
            active_sample_time = sample_time[action_rows]
            action_embeddings, noisy_actions, _ = self.action_preprocessor.noisy_training_input(
                active_action_chunk,
                active_sample_time,
                active_dof_mask,
            )
            flow_inputs = (active_action_chunk, active_dof_mask, active_sample_time, noisy_actions)
        else:
            self._last_prefix_input_ids = input_ids.detach()

        hidden_states = self._hidden_states(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            moe_token_types=moe_token_types,
            action_embeddings=action_embeddings,
        )
        text_loss = self._text_cross_entropy(hidden_states, text_labels) if text_labels is not None else None

        flow_loss = None
        if flow_inputs is not None:
            active_action_chunk, active_dof_mask, active_sample_time, noisy_actions = flow_inputs
            action_hidden = hidden_states[action_token_mask, : self.config.action_hidden_size]
            velocity = self.action_preprocessor.action_proj_back(action_hidden.float())
            expanded_time = active_sample_time[:, None, None].expand_as(active_action_chunk).reshape(-1, 26)
            prediction = (1 - expanded_time) * velocity + noisy_actions.reshape(-1, 26)
            per_elem_loss = (prediction - active_action_chunk.reshape(-1, 26).float()).square()
            valid_mask = active_dof_mask.reshape(-1, 26).float()
            if flow_loss_mask is not None:
                valid_mask = valid_mask * flow_loss_mask[action_rows].reshape(-1, 1).float()
            if reduction == "none":
                horizon = active_action_chunk.shape[1]
                row_loss = (per_elem_loss * valid_mask).view(-1, horizon, 26).sum(dim=(1, 2))
                row_denom = valid_mask.view(-1, horizon, 26).sum(dim=(1, 2)).clamp_min(1)
                flow_loss = row_loss / row_denom
            else:
                flow_loss = (per_elem_loss * valid_mask).sum() / valid_mask.sum().clamp_min(1)

        losses = [value for value in (flow_loss, text_loss) if value is not None]
        total_loss = sum(losses) if losses else None
        return WallOSS05Output(loss=total_loss, flow_loss=flow_loss, text_loss=text_loss)

    @torch.no_grad()
    def generate_flow_action(
        self,
        *,
        input_ids: Tensor,
        attention_mask: Tensor,
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        moe_token_types: Tensor,
        dof_mask: Tensor,
        action_horizon: int,
        action_dim: int,
        num_inference_timesteps: int,
        noise: Tensor | None = None,
        inference_delay: int | None = None,
        prev_chunk_left_over: Tensor | None = None,
        execution_horizon: int | None = None,
        blend_steps: int = 6,
        guidance_mode: str | None = None,
        **_: Any,
    ) -> dict[str, Tensor]:
        if action_dim != 26:
            raise ValueError("Wall-OSS-0.5 has a fixed 26D action space.")
        batch_size = input_ids.shape[0]
        if noise is None:
            noisy_actions = torch.randn(
                batch_size,
                action_horizon,
                action_dim,
                device=input_ids.device,
                dtype=torch.float32,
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
            raise ValueError("Flow inputs must end with exactly action_horizon contiguous action tokens.")
        self._last_prefix_input_ids = input_ids[:, :prefix_length].detach()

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

        rtc_active = self.rtc_processor is not None and self.rtc_processor.rtc_config.enabled
        condition = None
        if rtc_active and prev_chunk_left_over is not None and prev_chunk_left_over.shape[-2] > 0:
            condition = build_model_space_rtc_condition(
                prev_chunk_left_over,
                dof_mask=dof_mask_f,
                action_horizon=action_horizon,
                action_dim=action_dim,
                committed_steps=inference_delay or 1,
                guidance_horizon=execution_horizon,
                blend_steps=blend_steps,
                max_guidance=float(self.rtc_processor.rtc_config.max_guidance_weight),
                guidance_mode=guidance_mode or self.rtc_guidance_mode,
                schedule=self.rtc_processor.rtc_config.prefix_attention_schedule,
            )

        suffix_types = moe_token_types[:, prefix_length:].long()
        suffix_mask = causal_mask[:, prefix_length:]
        suffix_pos = positions[:, :, prefix_length:]
        suffix_rope = tuple(value[..., prefix_length:, :] for value in position_embeddings)
        embeddings_dtype = embeddings.dtype

        grad_params: list[nn.Parameter] = []
        use_vjp = condition is not None and condition.guidance_mode == "pi_vjp"
        try:
            if use_vjp:
                grad_params = [param for param in self.parameters() if param.requires_grad]
                for param in grad_params:
                    param.requires_grad_(False)
                with torch.inference_mode(False):
                    noisy_actions = noisy_actions.detach().clone()
                    times = times.detach().clone()
                    dof_mask_f = dof_mask_f.detach().clone()
                    if padding_velocity is not None:
                        padding_velocity = padding_velocity.detach().clone()
                    suffix_types = suffix_types.detach().clone()
                    suffix_mask = suffix_mask.detach().clone()
                    suffix_pos = suffix_pos.detach().clone()
                    suffix_rope = tuple(value.detach().clone() for value in suffix_rope)
                    prefix_cache = tuple((k.detach().clone(), v.detach().clone()) for k, v in prefix_cache)

            for index in range(num_inference_timesteps):
                t_wall = times[index]

                def _base_velocity(cur_t: Tensor, actions_x: Tensor) -> Tensor:
                    cur_timestep = cur_t.expand(batch_size) if cur_t.ndim == 0 else cur_t
                    action_embeddings = self.action_preprocessor.embed(cur_timestep, actions_x, dof_mask_f)
                    hidden_states, _ = self.model(
                        action_embeddings.to(embeddings_dtype),
                        suffix_types,
                        suffix_mask,
                        suffix_pos,
                        past_key_values=prefix_cache,
                        position_embeddings=suffix_rope,
                    )
                    action_hidden = hidden_states[..., : self.config.action_hidden_size]
                    vel = self.action_preprocessor.action_proj_back(action_hidden.float())
                    vel = vel.view(batch_size, action_horizon, action_dim)
                    if padding_velocity is not None:
                        vel = vel * dof_mask_f + padding_velocity * (1.0 - dof_mask_f)
                    return vel

                if condition is not None:
                    velocity = guided_velocity(
                        _base_velocity,
                        noisy_actions,
                        t_wall,
                        condition,
                        dof_mask_f,
                    )
                else:
                    velocity = _base_velocity(t_wall, noisy_actions)

                noisy_actions = (noisy_actions + (times[index + 1] - times[index]) * velocity).detach()
        finally:
            for param in grad_params:
                param.requires_grad_(True)

        return {"predict_action": noisy_actions}


class WallOSS05Policy(PreTrainedPolicy):
    """Native LeRobot implementation of Wall-OSS-0.5."""

    config_class = WallOSS05Config
    name = "wall_oss_05"
    _fsdp_wrap_modules = ["WallOSS05DecoderLayer", "Qwen2_5_VLVisionBlock"]

    def __init__(
        self,
        config: WallOSS05Config,
        dataset_stats: dict | None = None,
        dataset_meta: Any | None = None,
        load_model: bool = True,
        **kwargs: Any,
    ):
        del dataset_stats, dataset_meta, kwargs
        super().__init__(config)
        config.validate_features()
        self.config = config
        self._queues: dict[str, deque[Tensor]] = {}
        self._evo_rlt_anchor_queue: deque[Any] = deque()
        self._rtc_lock = Lock()
        self._rtc_inference_lock = Lock()
        self._rtc_action_queue: ActionQueue | None = None
        self._rtc_latency_budget: LatencyBudget | None = None
        self._rtc_next_query_time: float = 0.0
        self._rtc_last_action: Tensor | None = None
        self._rtc_last_anchor_ctx: Any = None
        self._rtc_worker: Thread | None = None
        self._rtc_worker_error: Exception | None = None
        self._rtc_generation: int = 0
        self._rtc_anchor_ctx: Any = None
        self._rtc_cuda_stream: torch.cuda.Stream | None = None
        self.processor: Qwen2_5_VLProcessor | None = None
        self.rtc_processor: RTCProcessor | None = None
        self.init_rtc_processor()
        if load_model:
            self._initialize_model()
        self.reset()

    def _initialize_model(self) -> None:
        model_config = self.config.vlm_backbone_config
        model_config.vision_config._attn_implementation = "sdpa"
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.config.torch_dtype)
            self.model = WallOSS05Model(
                model_config,
                rtc_processor=self.rtc_processor,
                inference_padding=self.config.inference_padding,
                rtc_guidance_mode=self.config.rtc_guidance_mode,
            )
        finally:
            torch.set_default_dtype(previous_dtype)
        self.model.model.gradient_checkpointing = bool(self.config.gradient_checkpointing)
        self.model.action_preprocessor.float()
        for module in self.model.model.modules():
            if isinstance(module, WallOSS05RMSNorm):
                module.float()

    def init_rtc_processor(self) -> None:
        """Initialize RTC processor and async queue runtime if RTC is configured."""
        self.rtc_processor = None
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)
        model_value = getattr(self, "model", None)
        if model_value is not None:
            model_value.rtc_processor = self.rtc_processor
            model_value.inference_padding = self.config.inference_padding
            model_value.rtc_guidance_mode = self.config.rtc_guidance_mode
        self._reset_rtc_runtime()

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def _rtc_refill_threshold(self) -> int:
        configured = getattr(self.config, "rtc_action_queue_size_to_get_new_actions", None)
        if configured is not None:
            return int(configured)
        horizon = int(self.config.rtc_config.execution_horizon) if self.config.rtc_config is not None else 10
        return min(self.config.chunk_size, max(1, horizon, self.config.chunk_size - 6))

    def _get_rtc_cuda_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        if self._rtc_cuda_stream is None or self._rtc_cuda_stream.device != device:
            self._rtc_cuda_stream = torch.cuda.Stream(device=device)
        return self._rtc_cuda_stream

    def _clone_rtc_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        from evo_rlt.adapters.lerobot.policies.relative_action_processor import EVO_RLT_ANCHOR_CTX_KEY

        cloned: dict[str, Any] = {}
        with torch.inference_mode(False):
            for key, value in batch.items():
                if key == WALL_OSS_LAZY_TOKENIZER:
                    cloned[key] = value
                elif key == EVO_RLT_ANCHOR_CTX_KEY and value is not None:
                    cloned[key] = copy.deepcopy(value)
                elif isinstance(value, Tensor):
                    cloned[key] = value.detach().clone()
                elif isinstance(value, list):
                    cloned[key] = list(value)
                else:
                    cloned[key] = copy.deepcopy(value)
        return cloned

    def _raise_rtc_worker_error(self) -> None:
        with self._rtc_lock:
            error = self._rtc_worker_error
            self._rtc_worker_error = None
        if error is not None:
            raise error

    def _join_finished_rtc_worker(self) -> None:
        worker = self._rtc_worker
        if worker is None or worker.is_alive():
            return
        worker.join()
        if self._rtc_worker is worker:
            self._rtc_worker = None

    def _wait_for_rtc_worker(self) -> None:
        worker = self._rtc_worker
        if worker is None:
            return
        worker.join()
        if self._rtc_worker is worker:
            self._rtc_worker = None
        self._raise_rtc_worker_error()

    def _reset_rtc_runtime(self) -> None:
        with self._rtc_lock:
            self._rtc_generation += 1
            worker = self._rtc_worker
            self._rtc_worker = None
        # Join outside _rtc_lock so an in-flight worker checking generation never deadlocks.
        if worker is not None:
            worker.join()
        with self._rtc_lock:
            if self._rtc_enabled():
                self._rtc_action_queue = ActionQueue(self.config.rtc_config)
                self._rtc_latency_budget = LatencyBudget(self.config.rtc_latency_budget_s)
            else:
                self._rtc_action_queue = None
                self._rtc_latency_budget = None
            self._rtc_next_query_time = 0.0
            self._rtc_last_action = None
            self._rtc_last_anchor_ctx = None
            self._rtc_anchor_ctx = None
            self._rtc_worker_error = None

    def _get_processor(self) -> Qwen2_5_VLProcessor:
        if self.processor is None:
            repo_id, revision = _split_hub_reference(
                self.config.pretrained_name_or_path, self.config.tokenizer_revision
            )
            self.processor = _load_qwen_processor(repo_id, revision=revision)
        return self.processor

    def reset(self) -> None:
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}
        self._evo_rlt_anchor_queue = deque(maxlen=self.config.n_action_steps)
        self._reset_rtc_runtime()

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        scheduler = getattr(getattr(self.model, "config", None), "noise_scheduler", None) or {}
        alpha = float(scheduler.get("beta_alpha", 1.5))
        beta = float(scheduler.get("beta_beta", 1.0))
        scale = float(scheduler.get("s", 0.999))
        time_shift = float(scheduler.get("time_shift", 1.0))
        sample = torch.distributions.Beta(alpha, beta).sample((batch_size,)).to(device)
        sample_time = 1 - sample
        if time_shift != 1:
            sample_time = (time_shift * sample_time) / (1 + (time_shift - 1) * sample_time)
        return sample_time * scale

    @staticmethod
    def _pretokenized_inputs(batch: dict[str, Any]) -> dict[str, Tensor]:
        if "input_ids" not in batch and WALL_OSS_LAZY_TOKENIZER in batch:
            lazy_tok = batch.get(WALL_OSS_LAZY_TOKENIZER)
            if lazy_tok is not None:
                lazy_tok.tokenize_batch(batch)
        names = (
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "moe_token_types",
            "dof_mask",
            "text_labels",
        )
        inputs = {name: batch[name] for name in names if name in batch}
        required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "moe_token_types"}
        missing = sorted(required - inputs.keys())
        if missing:
            raise ValueError(
                f"Wall-OSS-0.5 requires tokenized inputs from its policy preprocessor; missing {missing}."
            )
        return inputs

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict[str, float]]:
        inputs = self._pretokenized_inputs(batch)
        action_mask = inputs["dof_mask"]
        predict_actions = batch.get(
            WALL_OSS_PREDICT_ACTIONS,
            torch.ones(action_mask.shape[0], device=action_mask.device, dtype=torch.bool),
        )
        actions = batch[ACTION]
        if actions.ndim != 3 or actions.shape[-1] != self.config.max_action_dim:
            raise ValueError(f"Expected canonical actions shaped (B,H,26), got {tuple(actions.shape)}.")

        horizon = actions.shape[1]
        if horizon > self.config.chunk_size:
            raise ValueError(
                f"Action horizon {horizon} exceeds configured chunk_size {self.config.chunk_size}."
            )
        if horizon < self.config.chunk_size:
            pad = self.config.chunk_size - horizon
            actions = torch.nn.functional.pad(actions, (0, 0, 0, pad))
            action_mask[:, horizon:] = False

        inputs["dof_mask"] = action_mask.to(inputs["input_ids"].device)
        inputs["sample_time"] = self._sample_time(actions.shape[0], actions.device)

        flow_loss_mask = action_mask.any(dim=-1)
        flow_loss_mask &= predict_actions[:, None].to(flow_loss_mask.device)
        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is not None:
            valid = ~action_is_pad.to(flow_loss_mask.device, dtype=torch.bool)
            flow_loss_mask[:, : valid.shape[1]] &= valid
        outputs = self.model(
            **inputs,
            action_chunk=actions,
            flow_loss_mask=flow_loss_mask.to(actions.device),
            reduction=reduction,
            mode="train",
        )
        flow_loss = outputs.flow_loss
        text_loss = getattr(outputs, "text_loss", None)
        loss = None
        if flow_loss is not None:
            loss = self.config.flow_loss_weight * flow_loss
        if text_loss is not None:
            weighted_text_loss = self.config.text_loss_weight * text_loss
            loss = weighted_text_loss if loss is None else loss + weighted_text_loss
        if loss is None:
            raise RuntimeError(
                "Wall-OSS-0.5 batch produced neither action nor text supervision."
            )
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Wall-OSS-0.5 produced a non-finite training loss.")
        loss_scalar = float(loss.detach().mean()) if loss.ndim > 0 else float(loss.detach())
        metrics: dict[str, float] = {"loss": loss_scalar}
        if flow_loss is not None:
            metrics["flow_loss"] = (
                float(flow_loss.detach().mean()) if flow_loss.ndim > 0 else float(flow_loss.detach())
            )
        if text_loss is not None:
            metrics["text_loss"] = float(text_loss.detach())
        return loss, metrics

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], *, noise: Tensor | None = None, **kwargs: Any
    ) -> Tensor:
        inputs = self._pretokenized_inputs(batch)
        output = self.model.generate_flow_action(
            action_horizon=self.config.chunk_size,
            action_dim=self.config.max_action_dim,
            num_inference_timesteps=self.config.num_inference_timesteps,
            noise=noise,
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
            blend_steps=kwargs.get("blend_steps", self.config.rtc_blend_steps),
            guidance_mode=kwargs.get("guidance_mode", self.config.rtc_guidance_mode),
            **inputs,
        )
        return output["predict_action"]

    def supports_text_generation(self) -> bool:
        return True

    @torch.no_grad()
    def generate_text(self, batch: dict[str, Tensor]) -> str:
        if not hasattr(self, "model"):
            raise RuntimeError("Wall-OSS-0.5 model is not loaded.")
        processor = self._get_processor()
        inputs = self._pretokenized_inputs(batch)
        output_ids = self.model.generate_text(
            **inputs,
            max_new_tokens=100,
            min_new_tokens=0,
            temperature=self.config.text_temperature,
            top_p=self.config.text_top_p,
            eos_token_id=processor.tokenizer.eos_token_id,
        )
        outputs = [
            text.strip()
            for text in processor.tokenizer.batch_decode(
                output_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        ]
        return _require_single_text_output(outputs, policy_name="Wall-OSS-0.5")

    def _prepare_rtc_request(
        self, batch: dict[str, Any], *, noise: Tensor | None = None
    ) -> tuple[dict[str, Any], Tensor | None, int, int, int, float, int, Any, Tensor | None]:
        if (
            self._rtc_action_queue is None
            or self._rtc_latency_budget is None
            or self.config.rtc_config is None
        ):
            raise RuntimeError("Wall-OSS-0.5 RTC runtime is not initialized.")

        dt = 1.0 / float(self.config.rtc_fps)
        with self._rtc_lock:
            prev_actions = self._rtc_action_queue.get_left_over()
            if prev_actions is not None:
                if prev_actions.shape[0] == 0:
                    prev_actions = None
                else:
                    with torch.inference_mode(False):
                        prev_actions = prev_actions.detach().clone()
            action_index_before_inference = self._rtc_action_queue.get_action_index()
            generation = self._rtc_generation
            prev_anchor_ctx = self._rtc_anchor_ctx

        est_s = self._rtc_latency_budget.estimate_seconds() + float(self.config.rtc_guard_s)
        estimated_steps = elapsed_steps(est_s, dt)
        cfg_horizon = int(self.config.rtc_config.execution_horizon)
        max_committed = self.config.chunk_size - 2
        if prev_actions is not None:
            max_committed = min(max_committed, int(prev_actions.shape[0]))
        if self.config.rtc_action_queue_size_to_get_new_actions is not None:
            committed_steps = min(max(1, estimated_steps), max(1, max_committed))
            guidance_horizon = (
                cfg_horizon
                if cfg_horizon > committed_steps
                else min(committed_steps + int(self.config.rtc_blend_steps), self.config.chunk_size - 1)
            )
        else:
            committed_steps = min(max(1, estimated_steps), max(1, max_committed))
            guidance_horizon = min(
                max(
                    committed_steps + int(self.config.rtc_blend_steps),
                    cfg_horizon if cfg_horizon != 10 else 0,
                ),
                self.config.chunk_size - 1,
            )

        cloned_batch = self._clone_rtc_batch(batch)
        cloned_noise: Tensor | None = None
        if noise is not None:
            with torch.inference_mode(False):
                cloned_noise = noise.detach().clone()
        return (
            cloned_batch,
            prev_actions,
            committed_steps,
            guidance_horizon,
            action_index_before_inference,
            time.perf_counter(),
            generation,
            prev_anchor_ctx,
            cloned_noise,
        )

    def _predict_and_merge_rtc_chunk(
        self,
        batch: dict[str, Any],
        prev_actions: Tensor | None,
        committed_steps: int,
        guidance_horizon: int,
        action_index_before_inference: int,
        request_start_time: float,
        generation: int,
        prev_anchor_ctx: Any = None,
        noise: Tensor | None = None,
    ) -> None:
        from evo_rlt.adapters.lerobot.policies.relative_action_processor import EVO_RLT_ANCHOR_CTX_KEY

        if (
            self._rtc_action_queue is None
            or self._rtc_latency_budget is None
            or self.config.rtc_config is None
        ):
            raise RuntimeError("Wall-OSS-0.5 RTC runtime is not initialized.")
        if generation != self._rtc_generation:
            return

        ref_tensor = batch.get("observation.state")
        if not isinstance(ref_tensor, Tensor):
            ref_tensor = batch.get("input_ids")
        batch_device = ref_tensor.device if isinstance(ref_tensor, Tensor) else next(self.parameters()).device
        rtc_stream = self._get_rtc_cuda_stream(batch_device)

        with torch.inference_mode(False), self._rtc_inference_lock:
            if generation != self._rtc_generation:
                return
            if rtc_stream is not None:
                rtc_stream.wait_stream(torch.cuda.default_stream(batch_device))
            stream_ctx = torch.cuda.stream(rtc_stream) if rtc_stream is not None else nullcontext()
            with stream_ctx:
                if prev_actions is not None and prev_anchor_ctx is not None:
                    new_anchor_ctx = batch.get(EVO_RLT_ANCHOR_CTX_KEY) if isinstance(batch, dict) else None
                    if new_anchor_ctx is not None:
                        prev_actions = prev_anchor_ctx.step.reanchor_normalized_actions(
                            prev_actions,
                            prev_anchor_ctx.raw_state,
                            new_anchor_ctx.raw_state,
                            clamp=False,
                        )

                chunk = self.predict_action_chunk(
                    batch,
                    noise=noise,
                    inference_delay=committed_steps,
                    prev_chunk_left_over=prev_actions,
                    execution_horizon=guidance_horizon,
                    blend_steps=self.config.rtc_blend_steps,
                    guidance_mode=self.config.rtc_guidance_mode,
                )

                if generation != self._rtc_generation:
                    if rtc_stream is not None:
                        rtc_stream.synchronize()
                    return
                if chunk.shape[0] != 1:
                    raise ValueError(f"Wall-OSS-0.5 RTC expects batch size 1, got {chunk.shape[0]}")
                original_actions = chunk.squeeze(0).detach()
                if rtc_stream is not None:
                    rtc_stream.synchronize()

        new_latency = time.perf_counter() - request_start_time
        if prev_actions is not None and new_latency > 0.0:
            self._rtc_latency_budget.observe(new_latency)
        dt = 1.0 / float(self.config.rtc_fps)
        elapsed = elapsed_steps(new_latency, dt)

        with self._rtc_lock:
            if generation != self._rtc_generation:
                return
            cur_idx = self._rtc_action_queue.get_action_index()
            consumed = max(0, cur_idx - action_index_before_inference)
            delay = 0 if prev_actions is None else merge_delay(elapsed, consumed)
            if delay < int(original_actions.shape[0]):
                self._rtc_action_queue.merge(
                    original_actions,
                    original_actions,
                    delay,
                    cur_idx - delay,
                )
                self._rtc_anchor_ctx = batch.get(EVO_RLT_ANCHOR_CTX_KEY) if isinstance(batch, dict) else None
            rem_s = self._rtc_action_queue.qsize() * dt
            wait_s = min(
                float(self.config.rtc_replan_interval_s),
                max(0.0, rem_s - self._rtc_latency_budget.estimate_seconds() - float(self.config.rtc_guard_s)),
            )
            self._rtc_next_query_time = time.perf_counter() + wait_s

        log.debug(
            "[Wall-OSS-0.5 RTC] latency=%.1fms committed=%d horizon=%d elapsed=%d consumed=%d delay=%d qsize=%d",
            new_latency * 1000.0,
            committed_steps,
            guidance_horizon,
            elapsed,
            consumed,
            delay,
            self._rtc_action_queue.qsize(),
        )

    def _run_rtc_worker(
        self,
        batch: dict[str, Any],
        prev_actions: Tensor | None,
        committed_steps: int,
        guidance_horizon: int,
        action_index_before_inference: int,
        request_start_time: float,
        generation: int,
        prev_anchor_ctx: Any = None,
        noise: Tensor | None = None,
    ) -> None:
        try:
            self._predict_and_merge_rtc_chunk(
                batch,
                prev_actions,
                committed_steps,
                guidance_horizon,
                action_index_before_inference,
                request_start_time,
                generation,
                prev_anchor_ctx=prev_anchor_ctx,
                noise=noise,
            )
        except Exception as error:
            with self._rtc_lock:
                if generation == self._rtc_generation:
                    self._rtc_worker_error = error

    def _select_action_rtc(
        self, batch: dict[str, Tensor], *, noise: Tensor | None = None
    ) -> Tensor:
        if (
            self.rtc_processor is None
            or self.rtc_processor.rtc_config is not self.config.rtc_config
            or self._rtc_action_queue is None
            or self._rtc_latency_budget is None
        ):
            self.init_rtc_processor()
        if self._rtc_action_queue is None:
            raise RuntimeError("Wall-OSS-0.5 RTC action queue is not initialized.")

        self._join_finished_rtc_worker()
        self._raise_rtc_worker_error()

        computed_sync = False
        if self._rtc_action_queue.empty() and self._rtc_last_action is None:
            self._wait_for_rtc_worker()
            self._raise_rtc_worker_error()
            if self._rtc_action_queue.empty():
                self._predict_and_merge_rtc_chunk(*self._prepare_rtc_request(batch, noise=noise))
                computed_sync = True

        # Prepare leftover & index before popping current tick so prev_actions[0] matches obs_k.
        pending_request = None
        if not computed_sync and (self._rtc_worker is None or not self._rtc_worker.is_alive()):
            self._join_finished_rtc_worker()
            self._raise_rtc_worker_error()
            if self.config.rtc_action_queue_size_to_get_new_actions is not None:
                should_replan = self._rtc_action_queue.qsize() <= int(
                    self.config.rtc_action_queue_size_to_get_new_actions
                )
            else:
                should_replan = (
                    self._rtc_action_queue.empty() or time.perf_counter() >= self._rtc_next_query_time
                )
            if should_replan:
                pending_request = self._prepare_rtc_request(batch, noise=noise)

        with self._rtc_lock:
            action = self._rtc_action_queue.get()
            active_anchor_ctx = self._rtc_anchor_ctx
            if action is not None:
                self._rtc_last_action = action.detach().clone()
                self._rtc_last_anchor_ctx = active_anchor_ctx
            elif self._rtc_last_action is not None:
                action = self._rtc_last_action.detach().clone()
                active_anchor_ctx = self._rtc_last_anchor_ctx

        if action is None:
            raise RuntimeError("Wall-OSS-0.5 RTC action queue is empty after bootstrap.")

        if pending_request is not None:
            self._rtc_worker = Thread(target=self._run_rtc_worker, args=pending_request, daemon=True)
            self._rtc_worker.start()

        if active_anchor_ctx is not None:
            active_anchor_ctx.step.set_post_anchor(active_anchor_ctx.raw_state)
        return action.unsqueeze(0)

    @torch.no_grad()
    def select_action(
        self, batch: dict[str, Tensor], *, noise: Tensor | None = None, **kwargs: Any
    ) -> Tensor:
        from evo_rlt.adapters.lerobot.policies.relative_action_processor import EVO_RLT_ANCHOR_CTX_KEY

        if self._rtc_enabled():
            return self._select_action_rtc(batch, noise=noise)

        if not self._queues[ACTION]:
            chunk = self.predict_action_chunk(batch, noise=noise, **kwargs)
            self._queues[ACTION].extend(chunk[:, : self.config.n_action_steps].transpose(0, 1))
            self._evo_rlt_anchor_queue.clear()
            ctx = batch.get(EVO_RLT_ANCHOR_CTX_KEY) if isinstance(batch, dict) else None
            if ctx is not None:
                self._evo_rlt_anchor_queue.extend([ctx] * len(self._queues[ACTION]))
        if self._evo_rlt_anchor_queue:
            ctx = self._evo_rlt_anchor_queue.popleft()
            ctx.step.set_post_anchor(ctx.raw_state)
        return self._queues[ACTION].popleft()

    def _save_pretrained(self, save_directory: Path) -> None:
        super()._save_pretrained(save_directory)
        src_dir = Path(self.config.pretrained_name_or_path)
        if src_dir.is_dir():
            for name in _TOKENIZER_ASSET_FILES:
                src_file = src_dir / name
                dst_file = save_directory / name
                if src_file.is_file() and not dst_file.exists():
                    shutil.copy2(src_file, dst_file)
        elif self.processor is not None:
            self.processor.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(
        cls: type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = False,
        **kwargs: Any,
    ) -> T:
        model_id = str(pretrained_name_or_path)
        model_dir = Path(model_id) if os.path.isdir(model_id) else None

        if config is None:
            if model_dir is not None:
                config = load_wall_oss_05_config_from_dir(model_dir)
                config.pretrained_path = model_dir
            else:
                config = PreTrainedConfig.from_pretrained(
                    pretrained_name_or_path=pretrained_name_or_path,
                    force_download=force_download,
                    resume_download=resume_download,
                    proxies=proxies,
                    token=token,
                    cache_dir=cache_dir,
                    local_files_only=local_files_only,
                    revision=revision,
                    **kwargs,
                )

        if isinstance(config, WallOSS05Config) and config.vlm_config is None:
            if model_dir is not None and (model_dir / CONFIG_NAME).is_file():
                raw_cfg = json.loads((model_dir / CONFIG_NAME).read_text(encoding="utf-8"))
            else:
                cfg_file = hf_hub_download(
                    repo_id=model_id,
                    filename=CONFIG_NAME,
                    revision=revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    resume_download=resume_download,
                    token=token,
                    local_files_only=local_files_only,
                )
                raw_cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
            config.vlm_config = adapt_wall_oss_05_raw_config(raw_cfg, model_dir=model_dir)

        if (
            isinstance(config, WallOSS05Config)
            and model_dir is not None
            and (model_dir / "tokenizer.json").is_file()
            and (
                (model_dir / "preprocessor_config.json").is_file()
                or (model_dir / "processor_config.json").is_file()
            )
        ):
            config.pretrained_name_or_path = str(model_dir.resolve())

        return super().from_pretrained(
            pretrained_name_or_path,
            config=config,
            force_download=force_download,
            resume_download=resume_download,
            proxies=proxies,
            token=token,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            strict=strict,
            **kwargs,
        )

    @classmethod
    def _load_as_safetensor(cls, model: T, model_file: str, map_location: str, strict: bool) -> T:
        del strict
        with open(model_file, "rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            header_keys = [
                k for k in json.loads(fh.read(header_len).decode("utf-8")).keys() if k != "__metadata__"
            ]

        is_raw_author = not any(
            k.startswith(("model.visual.", "model.model.", "model.action_preprocessor."))
            for k in header_keys
        )

        raw_state = load_safetensors_file(model_file, device="cpu")
        if is_raw_author:
            remapped: dict[str, Tensor] = {}
            dropped_norm = 0
            for key, tensor in raw_state.items():
                if "normalizer_" in key:
                    dropped_norm += 1
                    continue
                remapped[f"model.{key}"] = tensor
            log.info(
                "Remapped %d neural tensors (%d author normalizer tensors excluded) from raw Wall-OSS-0.5 checkpoint",
                len(remapped),
                dropped_norm,
            )
            state_to_load = remapped
        else:
            state_to_load = raw_state

        if "model.model.embed_tokens.weight" not in state_to_load and "model.lm_head.weight" in state_to_load:
            state_to_load = dict(state_to_load)
            state_to_load["model.model.embed_tokens.weight"] = state_to_load["model.lm_head.weight"]

        missing_keys, unexpected_keys = model.load_state_dict(state_to_load, strict=False)
        del raw_state, state_to_load
        allowed_missing = {"model.lm_head.weight"}
        fatal_missing = [k for k in missing_keys if k not in allowed_missing]
        if fatal_missing or unexpected_keys:
            log_model_loading_keys(missing_keys, unexpected_keys)
            raise RuntimeError(
                f"WallOSS05Policy checkpoint mismatch: missing={fatal_missing[:10]}, unexpected={unexpected_keys[:10]}"
            )
        model.model.tie_weights()
        model.to(map_location)
        return model
