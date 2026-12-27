"""Ported Wall-OSS-0.5 Real-Time Chunking (RTC) core and latency budget."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

_SUPPORTED_GUIDANCE_MODES = ("lerobot", "pi_vjp")


@dataclass(frozen=True)
class RTCCondition:
    """Model-space RTC conditioning tensor bundle for one flow denoising chunk."""

    prefix: Tensor
    weights: Tensor
    max_guidance: float = 10.0
    guidance_mode: str = "lerobot"


def normalize_prev_actions_length(prev_actions: Tensor, target_steps: int) -> Tensor:
    """Truncate or hold-pad a 2D prefix trajectory by repeating its final action."""
    if prev_actions.ndim != 2 or prev_actions.shape[0] < 1:
        raise ValueError(
            f"RTC requires a non-empty 2D prefix tensor, got shape {tuple(prev_actions.shape)}."
        )
    if target_steps < 1:
        raise ValueError(f"target_steps must be positive, got {target_steps}.")
    if prev_actions.shape[0] >= target_steps:
        return prev_actions[:target_steps].clone()
    hold = prev_actions[-1:].repeat(target_steps - prev_actions.shape[0], 1)
    return torch.cat((prev_actions, hold), dim=0)


def resolve_rtc_horizons(
    committed_steps: int,
    guidance_horizon: int | None,
    blend_steps: int,
    action_horizon: int,
) -> tuple[int, int]:
    """Resolve valid ``1 <= committed < end < action_horizon`` bounds."""
    if action_horizon < 3:
        raise ValueError(f"RTC requires action_horizon >= 3, got {action_horizon}.")
    committed = min(max(1, int(committed_steps)), action_horizon - 2)
    raw_end = (
        committed + max(1, int(blend_steps))
        if guidance_horizon is None
        else max(committed + 1, int(guidance_horizon))
    )
    end = min(raw_end, action_horizon - 1)
    return committed, end


def build_prefix_weights(
    committed_steps: int,
    guidance_horizon: int,
    action_horizon: int,
    *,
    schedule: Any = "LINEAR",
    guidance_mode: str = "lerobot",
    device: torch.device,
) -> Tensor:
    """Build ``(1, action_horizon, 1)`` RTC guidance weights matching ``wallx-git``."""
    if not (1 <= committed_steps < guidance_horizon < action_horizon):
        raise ValueError(
            f"Invalid RTC horizons: committed={committed_steps}, "
            f"guidance_horizon={guidance_horizon}, action_horizon={action_horizon}."
        )
    weights = torch.zeros((1, action_horizon, 1), dtype=torch.float32, device=device)
    weights[:, :committed_steps, 0] = 1.0
    n_taper = guidance_horizon - committed_steps
    sched_name = str(getattr(schedule, "value", schedule)).upper()

    if sched_name == "LINEAR":
        if guidance_mode == "lerobot":
            # Preserve CPU linspace rounding before moving to device, matching wallx-git/LeRobot.
            taper = torch.linspace(1.0, 0.0, n_taper + 2, dtype=torch.float32)[1:-1].to(device)
        else:
            taper = (
                torch.arange(n_taper, 0, -1, device=device, dtype=torch.float32)
                / float(n_taper + 1)
            )
    elif sched_name == "EXP":
        lin = torch.linspace(1.0, 0.0, n_taper + 2, dtype=torch.float32)[1:-1]
        taper = (lin * torch.expm1(lin).div(math.e - 1.0)).to(device)
    elif sched_name == "ONES":
        taper = torch.ones(n_taper, dtype=torch.float32, device=device)
    elif sched_name == "ZEROS":
        taper = torch.zeros(n_taper, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unsupported RTC prefix_attention_schedule: {schedule!r}")

    weights[0, committed_steps:guidance_horizon, 0] = taper
    return weights


def build_model_space_rtc_condition(
    prev_chunk_left_over: Tensor,
    *,
    dof_mask: Tensor,
    action_horizon: int,
    action_dim: int,
    committed_steps: int,
    guidance_horizon: int | None,
    blend_steps: int = 6,
    max_guidance: float = 10.0,
    guidance_mode: str = "lerobot",
    schedule: Any = "LINEAR",
) -> RTCCondition:
    """Construct a masked, hold-padded, zero-virtual-tail ``RTCCondition``."""
    if guidance_mode not in _SUPPORTED_GUIDANCE_MODES:
        raise ValueError(f"Unsupported RTC guidance_mode: {guidance_mode!r}")
    if not math.isfinite(max_guidance) or max_guidance < 0.0:
        raise ValueError(f"max_guidance must be finite and non-negative, got {max_guidance}.")

    if prev_chunk_left_over.ndim == 3:
        if prev_chunk_left_over.shape[0] != 1:
            raise ValueError(
                f"Wall-OSS-0.5 RTC supports batch size 1, got {tuple(prev_chunk_left_over.shape)}."
            )
        prev_2d = prev_chunk_left_over.squeeze(0)
    elif prev_chunk_left_over.ndim == 2:
        prev_2d = prev_chunk_left_over
    else:
        raise ValueError(
            f"Expected 2D or 3D prev_chunk_left_over, got {tuple(prev_chunk_left_over.shape)}."
        )

    if prev_2d.shape[0] < 1:
        raise ValueError("RTC prev_chunk_left_over must contain at least one timestep.")

    if dof_mask.ndim != 3 or dof_mask.shape[0] != 1 or dof_mask.shape[-1] != action_dim:
        raise ValueError(
            f"RTC requires dof_mask shaped (1, 1 or H, {action_dim}), got {tuple(dof_mask.shape)}."
        )
    if dof_mask.shape[1] not in (1, action_horizon):
        raise ValueError(
            f"RTC dof_mask horizon {dof_mask.shape[1]} does not match action_horizon={action_horizon}."
        )
    rows = dof_mask.to(device=dof_mask.device, dtype=torch.float32).reshape(-1, action_dim)
    if not ((rows == 0.0) | (rows == 1.0)).all() or not (rows == rows[:1]).all():
        raise ValueError("RTC requires a uniform binary dof_mask over the horizon.")
    active = rows[0].bool()
    d_real = int(active.sum().item())
    if d_real < 1:
        raise ValueError("RTC requires at least one active action dimension in dof_mask.")

    if prev_2d.shape[1] == action_dim:
        prev_active = prev_2d[:, active.to(prev_2d.device)]
    elif prev_2d.shape[1] == d_real:
        prev_active = prev_2d
    else:
        raise ValueError(
            f"RTC prefix width {prev_2d.shape[1]} matches neither action_dim={action_dim} "
            f"nor active_dims={d_real}."
        )

    if not torch.isfinite(prev_active).all():
        raise ValueError("RTC prev_chunk_left_over active channels must be finite.")

    committed, end = resolve_rtc_horizons(
        committed_steps=committed_steps,
        guidance_horizon=guidance_horizon,
        blend_steps=blend_steps,
        action_horizon=action_horizon,
    )
    held_active = normalize_prev_actions_length(prev_active, end)

    prefix = torch.zeros((1, action_horizon, action_dim), dtype=torch.float32, device=dof_mask.device)
    prefix[0, :end, active] = held_active.to(device=dof_mask.device, dtype=torch.float32)

    weights = build_prefix_weights(
        committed_steps=committed,
        guidance_horizon=end,
        action_horizon=action_horizon,
        schedule=schedule,
        guidance_mode=guidance_mode,
        device=dof_mask.device,
    )
    if not torch.isfinite(prefix).all() or not torch.isfinite(weights).all():
        raise ValueError("RTC condition tensors must be finite.")

    return RTCCondition(
        prefix=prefix,
        weights=weights,
        max_guidance=float(max_guidance),
        guidance_mode=guidance_mode,
    )


def guided_velocity(
    denoise: Callable[[Tensor, Tensor], Tensor],
    x: Tensor,
    t: Tensor,
    condition: RTCCondition,
    dof_mask: Tensor,
) -> Tensor:
    """Apply DOF-masked RTC guidance in Wall-OSS noise-at-0 / action-at-1 flow time."""
    mask_f = dof_mask.to(device=x.device, dtype=torch.float32)
    t_f = t.to(device=x.device, dtype=torch.float32)
    prefix = condition.prefix.to(device=x.device, dtype=torch.float32)
    weights = condition.weights.to(device=x.device, dtype=torch.float32)

    if condition.guidance_mode == "lerobot":
        with torch.no_grad():
            x_det = x.detach()
            velocity = denoise(t_f, x_det)
            endpoint = x_det + (1.0 - t_f) * velocity
            correction = (prefix - endpoint) * weights * mask_f
            tau = 1.0 - (1.0 - t_f)
            squared = (1.0 - tau) ** 2
            inv_r2 = (squared + tau**2) / squared
            c = torch.nan_to_num((1.0 - tau) / tau, posinf=condition.max_guidance)
            gain = torch.nan_to_num(c * inv_r2, posinf=condition.max_guidance)
            gain = gain.clamp(max=condition.max_guidance)
            result = velocity + gain * correction * mask_f
    elif condition.guidance_mode == "pi_vjp":
        with torch.inference_mode(False), torch.enable_grad():
            x_req = x.detach().clone().requires_grad_(True)
            t_req = t_f.detach().clone()
            velocity = denoise(t_req, x_req)
            endpoint = x_req + (1.0 - t_req) * velocity
            error = ((prefix.detach().clone() - endpoint) * weights.detach().clone() * mask_f.detach().clone()).detach()
            correction = torch.autograd.grad(endpoint, x_req, grad_outputs=error)[0]
        with torch.no_grad():
            gain = (t_f.square() + (1.0 - t_f).square()) / (t_f * (1.0 - t_f)).clamp_min(1e-8)
            gain = gain.clamp(max=condition.max_guidance)
            result = velocity.detach() + gain * correction.detach() * mask_f
    else:
        raise ValueError(f"Unsupported RTC guidance_mode: {condition.guidance_mode!r}")

    if not torch.isfinite(result).all():
        raise RuntimeError("Wall-OSS-0.5 RTC produced a non-finite velocity.")
    return result.detach()


class LatencyBudget:
    """Rolling p95 guided-inference latency budget floored by ``latency_budget_s``."""

    def __init__(self, latency_budget_s: float = 0.35, maxlen: int = 32) -> None:
        if not math.isfinite(latency_budget_s) or latency_budget_s < 0.0:
            raise ValueError(f"latency_budget_s must be finite and non-negative, got {latency_budget_s}.")
        if maxlen < 1:
            raise ValueError(f"maxlen must be positive, got {maxlen}.")
        self.latency_budget_s = float(latency_budget_s)
        self.samples: deque[float] = deque(maxlen=maxlen)

    def observe(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0.0:
            raise ValueError(f"Invalid RTC inference latency: {seconds!r}")
        self.samples.append(float(seconds))

    def estimate_seconds(self) -> float:
        p95 = float(np.percentile(self.samples, 95)) if self.samples else 0.0
        return max(self.latency_budget_s, p95)


def elapsed_steps(seconds: float, dt: float) -> int:
    """Convert elapsed wall-clock seconds into discrete control ticks."""
    if not math.isfinite(seconds) or seconds < 0.0:
        raise ValueError(f"Invalid RTC elapsed time: {seconds!r}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Invalid RTC dt: {dt!r}")
    return max(0, math.ceil(seconds / dt - 1e-9))


def merge_delay(elapsed: int, consumed: int) -> int:
    """Bound queue merge delay by actually consumed steps (holds never advance consumption)."""
    if (
        isinstance(elapsed, bool)
        or not isinstance(elapsed, int)
        or isinstance(consumed, bool)
        or not isinstance(consumed, int)
        or elapsed < 0
        or consumed < 0
    ):
        raise ValueError(f"Invalid RTC queue merge counts: elapsed={elapsed!r}, consumed={consumed!r}")
    return min(elapsed, consumed)
