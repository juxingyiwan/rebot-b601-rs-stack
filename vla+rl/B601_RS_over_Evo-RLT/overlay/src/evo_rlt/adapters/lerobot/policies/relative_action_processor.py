"""B601-aware chunk-anchor relative/absolute action processing for Evo-RLT."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
)
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import ACTION, OBS_STATE

log = logging.getLogger(__name__)

B601_ROBOT_TYPE = "seeed_b601_rs_follower"
B601_JOINT_ACTION_NAMES: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_yaw.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
B601_STATE_TO_ACTION_SCALE: tuple[float, ...] = (1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 6.0)
EVO_RLT_ANCHOR_CTX_KEY = "_evo_rlt_anchor_ctx"
_PI05_PATCH_ATTR = "_evo_rlt_anchor_patch_installed"


def _register_step_if_missing(name: str):
    def decorator(cls: type) -> type:
        if name not in ProcessorStepRegistry._registry:
            return ProcessorStepRegistry.register(name=name)(cls)
        cls._registry_name = name
        return cls

    return decorator


def is_b601_dataset_or_features(
    ds_meta_or_features: Any = None,
    robot_type: str | None = None,
) -> bool:
    """Return True when metadata, features, or robot_type identify a Seeed B601-RS arm."""
    if robot_type == B601_ROBOT_TYPE:
        return True
    if ds_meta_or_features is None:
        return False

    meta_robot_type = getattr(ds_meta_or_features, "robot_type", None)
    if meta_robot_type == B601_ROBOT_TYPE:
        return True

    info = getattr(ds_meta_or_features, "info", None)
    if isinstance(info, dict) and info.get("robot_type") == B601_ROBOT_TYPE:
        return True

    features = getattr(ds_meta_or_features, "features", ds_meta_or_features)
    if isinstance(features, dict):
        action_feat = features.get(ACTION)
        if isinstance(action_feat, dict):
            names = action_feat.get("names")
        else:
            names = getattr(action_feat, "names", None)
        if names is not None and tuple(names) == B601_JOINT_ACTION_NAMES:
            return True

    return False


def _validate_scale(scale: Sequence[float], dims: int) -> Tensor:
    scale_t = torch.tensor(list(scale[:dims]), dtype=torch.float32)
    if not torch.isfinite(scale_t).all() or (scale_t == 0).any():
        raise ValueError(f"state_to_action_scale entries must be finite and non-zero, got {scale!r}")
    return scale_t


def resolve_state_to_action_scale(
    ds_meta: Any = None,
    policy_cfg: Any = None,
    robot_type: str | None = None,
) -> list[float] | None:
    """Resolve physical-state-to-command-action scale vector if configured or B601."""
    if policy_cfg is not None:
        explicit = getattr(policy_cfg, "state_to_action_scale", None)
        if explicit is None:
            explicit = getattr(policy_cfg, "_evo_rlt_state_to_action_scale", None)
        if explicit is not None:
            return [float(x) for x in explicit]

    if is_b601_dataset_or_features(ds_meta, robot_type=robot_type):
        return list(B601_STATE_TO_ACTION_SCALE)

    if policy_cfg is not None:
        names = getattr(policy_cfg, "action_feature_names", None)
        if names is not None and tuple(names) == B601_JOINT_ACTION_NAMES:
            return list(B601_STATE_TO_ACTION_SCALE)

    return None


def _normalize_anchor_state(state: Tensor) -> Tensor:
    """Normalize a state tensor to 2D (B, state_dim) float32 on CPU or current device."""
    s = state.detach()
    if s.ndim == 3:
        s = s[:, -1]
    elif s.ndim == 1:
        s = s.unsqueeze(0)
    elif s.ndim != 2:
        raise ValueError(f"Expected 1D/2D/3D observation.state, got shape {tuple(s.shape)}")
    return s.to(dtype=torch.float32)


def _transform_scaled_actions(
    actions: Tensor,
    state: Tensor,
    mask: Sequence[bool],
    *,
    sign: float,
    scale: Sequence[float] | None = None,
) -> Tensor:
    """Shift masked action dims by ``sign * (state / scale)`` while keeping unmasked dims untouched."""
    s = state.detach()
    if s.ndim == 3:
        s = s[:, -1]
    if actions.ndim == 1:
        if s.ndim == 2 and s.shape[0] == 1:
            s = s.squeeze(0)
    elif actions.ndim >= 2:
        if s.ndim == 1:
            s = s.unsqueeze(0)
    else:
        raise ValueError(f"Expected 1D/2D/3D actions tensor, got shape {tuple(actions.shape)}")

    dims = min(len(mask), actions.shape[-1], s.shape[-1])
    if dims == 0:
        return actions.clone()

    s_cmd = s[..., :dims].to(device=actions.device, dtype=torch.float32)
    if scale is not None:
        if len(scale) < dims:
            raise ValueError(f"state_to_action_scale length {len(scale)} < action dims {dims}")
        scale_t = _validate_scale(scale, dims).to(device=actions.device, dtype=torch.float32)
        s_cmd = s_cmd / scale_t

    mask_t = torch.tensor(list(mask[:dims]), dtype=torch.float32, device=actions.device)
    offset = (s_cmd * mask_t).to(dtype=actions.dtype)
    if actions.ndim == 3:
        offset = offset.unsqueeze(-2)

    out = actions.clone()
    out[..., :dims] = out[..., :dims] + sign * offset
    return out


def to_scaled_relative_actions(
    actions: Tensor,
    state: Tensor,
    mask: Sequence[bool],
    scale: Sequence[float] | None = None,
) -> Tensor:
    """Convert absolute command actions to chunk-anchor relative offsets: ``action - state / scale``."""
    return _transform_scaled_actions(actions, state, mask, sign=-1.0, scale=scale)


def to_scaled_absolute_actions(
    actions: Tensor,
    state: Tensor,
    mask: Sequence[bool],
    scale: Sequence[float] | None = None,
) -> Tensor:
    """Convert chunk-anchor relative offsets back to absolute commands: ``relative + state / scale``."""
    return _transform_scaled_actions(actions, state, mask, sign=1.0, scale=scale)


class _RelativeAnchorContext:
    """Non-tensor handle carrying the chunk-origin state and owning step across pipelines."""

    __slots__ = ("raw_state", "step")

    def __init__(self, raw_state: Tensor, step: EvoRLTRelativeActionsProcessorStep) -> None:
        self.raw_state = raw_state
        self.step = step

    def __deepcopy__(self, memo: dict[int, Any]) -> _RelativeAnchorContext:
        del memo
        return _RelativeAnchorContext(self.raw_state.detach().clone(), self.step)


@_register_step_if_missing("evo_rlt_relative_actions_processor")
@dataclass
class EvoRLTRelativeActionsProcessorStep(RelativeActionsProcessorStep):
    """RelativeActionsProcessorStep supporting B601 state-to-action unit scales and anchor latching."""

    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=lambda: ["gripper"])
    action_names: list[str] | None = None
    state_to_action_scale: list[float] | None = None
    _active_post_anchor: Tensor | None = field(default=None, init=False, repr=False)
    _normalizer_step: NormalizerProcessorStep | None = field(default=None, init=False, repr=False)
    _clamp_normalized: bool = field(default=False, init=False, repr=False)

    def reset(self) -> None:
        self._last_state = None
        self._active_post_anchor = None

    def set_post_anchor(self, raw_state: Tensor | None) -> None:
        """Pin the chunk-origin raw state for the next postprocessor invocation."""
        self._active_post_anchor = None if raw_state is None else _normalize_anchor_state(raw_state)

    def consume_post_anchor(self) -> Tensor | None:
        """Return and clear the pinned chunk-origin anchor, falling back to ``_last_state``."""
        if self._active_post_anchor is not None:
            anchor = self._active_post_anchor
            self._active_post_anchor = None
            return anchor
        return self._last_state

    def reanchor_normalized_actions(
        self,
        norm_actions: Tensor,
        old_raw_state: Tensor,
        new_raw_state: Tensor,
        *,
        clamp: bool = False,
    ) -> Tensor:
        """Re-express normalized relative actions anchored at ``old_raw_state`` into ``new_raw_state`` frame."""
        if not self.enabled or self._normalizer_step is None:
            return norm_actions
        old_s = _normalize_anchor_state(old_raw_state).cpu()
        new_s = _normalize_anchor_state(new_raw_state).cpu()
        if old_s.shape == new_s.shape and torch.allclose(old_s, new_s, atol=1e-6, rtol=0.0):
            return norm_actions

        action_feat = self._normalizer_step.features.get(ACTION)
        feat_dim = action_feat.shape[-1] if action_feat is not None and action_feat.shape else norm_actions.shape[-1]
        act_dim = min(int(feat_dim), int(norm_actions.shape[-1]))
        if act_dim <= 0:
            return norm_actions

        mask = self._build_mask(act_dim)
        # Keep normalization execution on whichever device already owns _tensor_stats so
        # background RTC threads never mutate NormalizerProcessorStep buffers across devices.
        tensor_stats = getattr(self._normalizer_step, "_tensor_stats", None) or {}
        action_stats = tensor_stats.get(ACTION) or {}
        norm_device = next(iter(action_stats.values())).device if action_stats else torch.device("cpu")
        x = norm_actions[..., :act_dim].detach().to(device=norm_device, dtype=torch.float32)
        raw_rel = self._normalizer_step._normalize_action(x, inverse=True)
        abs_act = to_scaled_absolute_actions(raw_rel, old_s, mask, scale=self.state_to_action_scale)
        new_rel = to_scaled_relative_actions(abs_act, new_s, mask, scale=self.state_to_action_scale)
        new_norm = self._normalizer_step._normalize_action(new_rel, inverse=False)
        if clamp and self._clamp_normalized:
            new_norm = new_norm.clamp(-1.0, 1.0)

        out = norm_actions.clone()
        out[..., :act_dim] = new_norm.to(device=norm_actions.device, dtype=norm_actions.dtype)
        return out

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE) if observation else None
        if state is not None:
            self._last_state = _normalize_anchor_state(state).clone()

        if not self.enabled:
            return transition

        new_transition = transition.copy()
        if state is None or self._last_state is None:
            return new_transition

        action = new_transition.get(TransitionKey.ACTION)
        if action is None:
            comp = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
            comp[EVO_RLT_ANCHOR_CTX_KEY] = _RelativeAnchorContext(self._last_state.clone(), self)
            new_transition[TransitionKey.COMPLEMENTARY_DATA] = comp
            return new_transition

        mask = self._build_mask(action.shape[-1])
        new_transition[TransitionKey.ACTION] = to_scaled_relative_actions(
            action,
            self._last_state,
            mask,
            scale=self.state_to_action_scale,
        )
        return new_transition

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "exclude_joints": list(self.exclude_joints),
            "action_names": list(self.action_names) if self.action_names is not None else None,
            "state_to_action_scale": (
                list(self.state_to_action_scale) if self.state_to_action_scale is not None else None
            ),
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@_register_step_if_missing("evo_rlt_absolute_actions_processor")
@dataclass
class EvoRLTAbsoluteActionsProcessorStep(AbsoluteActionsProcessorStep):
    """Inverse of EvoRLTRelativeActionsProcessorStep using latched chunk-origin anchors."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if not self.enabled:
            return transition

        if self.relative_step is None:
            raise RuntimeError(
                "EvoRLTAbsoluteActionsProcessorStep requires a paired relative_step "
                "but relative_step is None."
            )

        anchor = (
            self.relative_step.consume_post_anchor()
            if hasattr(self.relative_step, "consume_post_anchor")
            else self.relative_step._last_state
        )
        if anchor is None:
            raise RuntimeError(
                "EvoRLTAbsoluteActionsProcessorStep requires cached state from preprocessor "
                "before running postprocessor."
            )

        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is None:
            return new_transition

        mask = self.relative_step._build_mask(action.shape[-1])
        scale = getattr(self.relative_step, "state_to_action_scale", None)
        new_transition[TransitionKey.ACTION] = to_scaled_absolute_actions(
            action, anchor, mask, scale=scale
        )
        return new_transition


def reconnect_relative_absolute_steps(preprocessor: Any, postprocessor: Any) -> None:
    """Wire EvoRLT relative/absolute steps and normalizer references across pipelines."""
    pre_steps = getattr(preprocessor, "steps", ())
    post_steps = getattr(postprocessor, "steps", ())
    relative_step = next((s for s in pre_steps if isinstance(s, RelativeActionsProcessorStep)), None)
    if relative_step is None:
        return

    norm_step = next((s for s in pre_steps if isinstance(s, NormalizerProcessorStep)), None)
    has_clamp = any(type(s).__name__ == "WallOSS05ClampNormalizedProcessorStep" for s in pre_steps)
    if isinstance(relative_step, EvoRLTRelativeActionsProcessorStep):
        relative_step._normalizer_step = norm_step
        relative_step._clamp_normalized = has_clamp

    for step in post_steps:
        if isinstance(step, AbsoluteActionsProcessorStep):
            step.relative_step = relative_step


def install_pi05_anchor_queue_patch() -> None:
    """Latch chunk-origin anchors on PI05Policy.select_action so multi-step chunks do not drift."""
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    if getattr(PI05Policy, _PI05_PATCH_ATTR, False):
        return

    orig_select_action = PI05Policy.select_action
    orig_reset = PI05Policy.reset

    @wraps(orig_reset)
    def patched_reset(self, *args: Any, **kwargs: Any) -> Any:
        result = orig_reset(self, *args, **kwargs)
        self._evo_rlt_anchor_queue = deque(maxlen=getattr(getattr(self, "_action_queue", None), "maxlen", None))
        return result

    @wraps(orig_select_action)
    def patched_select_action(self, batch: dict[str, Any], *args: Any, **kwargs: Any) -> Tensor:
        queue = getattr(self, "_action_queue", None)
        was_empty = queue is None or len(queue) == 0
        action = orig_select_action(self, batch, *args, **kwargs)
        anchor_queue = getattr(self, "_evo_rlt_anchor_queue", None)
        if anchor_queue is None:
            anchor_queue = deque(maxlen=getattr(queue, "maxlen", None))
            self._evo_rlt_anchor_queue = anchor_queue

        if was_empty:
            anchor_queue.clear()
            ctx = batch.get(EVO_RLT_ANCHOR_CTX_KEY) if isinstance(batch, dict) else None
            if ctx is not None:
                ctx.step.set_post_anchor(ctx.raw_state)
                remaining = len(self._action_queue) if hasattr(self, "_action_queue") else 0
                if remaining > 0:
                    anchor_queue.extend([ctx] * remaining)
        elif anchor_queue:
            ctx = anchor_queue.popleft()
            ctx.step.set_post_anchor(ctx.raw_state)

        return action

    PI05Policy.reset = patched_reset
    PI05Policy.select_action = patched_select_action
    setattr(PI05Policy, _PI05_PATCH_ATTR, True)


def _to_float32_array(column: Any) -> np.ndarray:
    if isinstance(column, Tensor):
        return column.detach().cpu().to(dtype=torch.float32).numpy()
    return np.asarray(column, dtype=np.float32)


def _episode_last_indices(episode_indices: np.ndarray) -> np.ndarray:
    """Return the last dataset index of each frame's episode for contiguous episode blocks."""
    n = len(episode_indices)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    ep_ends = np.empty(n, dtype=np.int64)
    change_points = np.flatnonzero(episode_indices[1:] != episode_indices[:-1]) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points - 1, [n - 1]))
    for start, end in zip(starts, ends, strict=True):
        ep_ends[start : end + 1] = end
    return ep_ends


def compute_scaled_relative_action_stats(
    hf_dataset: Any,
    features: dict[str, Any],
    *,
    chunk_size: int,
    exclude_joints: list[str] | None = None,
    state_to_action_scale: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute quantile/mean/std stats of chunk-anchor relative actions in memory.

    Mirrors LeRobot chunk-based action loading: each start frame ``t`` loads ``[t, t + chunk_size)``
    clamped at the end of its episode and subtracts ``state[t] / scale`` on non-excluded joints.
    Never modifies dataset files on disk.
    """
    from lerobot.datasets.compute_stats import RunningQuantileStats

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if exclude_joints is None:
        exclude_joints = ["gripper"]

    action_meta = features.get(ACTION, {})
    action_dim = int(action_meta["shape"][0])
    action_names = action_meta.get("names")
    scale_list = [float(x) for x in state_to_action_scale] if state_to_action_scale is not None else None
    mask_step = EvoRLTRelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=list(exclude_joints),
        action_names=list(action_names) if action_names is not None else None,
        state_to_action_scale=scale_list,
    )
    mask = np.asarray(mask_step._build_mask(action_dim), dtype=np.float32)

    all_actions = _to_float32_array(hf_dataset[ACTION])
    all_states = _to_float32_array(hf_dataset[OBS_STATE])
    episode_indices = np.asarray(hf_dataset["episode_index"], dtype=np.int64)
    n_frames = len(episode_indices)
    if n_frames == 0:
        raise ValueError("Cannot compute relative action stats from an empty dataset")

    dims = min(len(mask), all_actions.shape[1], all_states.shape[1])
    states_cmd = all_states[:, :dims].copy()
    if scale_list is not None:
        if len(scale_list) < dims:
            raise ValueError(f"state_to_action_scale length {len(scale_list)} < action dims {dims}")
        scale_arr = np.asarray(scale_list[:dims], dtype=np.float32)
        if not np.isfinite(scale_arr).all() or (scale_arr == 0).any():
            raise ValueError(f"Invalid state_to_action_scale: {scale_list!r}")
        states_cmd /= scale_arr[None, :]
    anchor_offsets = states_cmd * mask[:dims][None, :]

    ep_ends = _episode_last_indices(episode_indices)
    offsets = np.arange(chunk_size, dtype=np.int64)
    running_stats = RunningQuantileStats()
    batch_size = 32_768
    for start in range(0, n_frames, batch_size):
        stop = min(start + batch_size, n_frames)
        starts = np.arange(start, stop, dtype=np.int64)
        frame_idx = np.minimum(starts[:, None] + offsets[None, :], ep_ends[starts, None])
        chunks = all_actions[frame_idx].copy()
        chunks[:, :, :dims] -= anchor_offsets[starts, None, :]
        running_stats.update(chunks.reshape(-1, all_actions.shape[1]))

    stats = running_stats.get_statistics()
    log.info(
        "Computed in-memory scaled relative action stats: frames=%d chunk_size=%d "
        "relative_dims=%d/%d scale=%s q01=%s q99=%s",
        n_frames,
        chunk_size,
        int(mask.sum()),
        len(mask),
        scale_list,
        np.round(stats["q01"], 3).tolist(),
        np.round(stats["q99"], 3).tolist(),
    )
    return stats
