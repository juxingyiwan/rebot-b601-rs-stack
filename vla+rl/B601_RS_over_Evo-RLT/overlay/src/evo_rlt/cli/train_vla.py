"""LeRobot VLA training with microbatches within each optimizer update."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import nullcontext
from functools import partial
from typing import Any

import numpy as np
import torch


def _slice_batch(value: Any, start: int, end: int, batch_size: int) -> Any:
    if isinstance(value, torch.Tensor):
        return value[start:end] if value.ndim and value.shape[0] == batch_size else value
    if isinstance(value, dict):
        sliced: dict[Any, Any] = {}
        grid = value.get("image_grid_thw")
        pixel_slice_bounds: tuple[int, int] | None = None
        if (
            isinstance(grid, torch.Tensor)
            and grid.ndim == 2
            and batch_size > 0
            and grid.shape[0] % batch_size == 0
        ):
            cams_per_sample = grid.shape[0] // batch_size
            img_start = start * cams_per_sample
            img_end = end * cams_per_sample
            sliced["image_grid_thw"] = grid[img_start:img_end]
            pv = value.get("pixel_values")
            if isinstance(pv, torch.Tensor) and pv.ndim == 2:
                counts = grid.prod(dim=-1)
                if int(counts.sum().item()) == pv.shape[0]:
                    p_start = int(counts[:img_start].sum().item())
                    p_end = int(counts[:img_end].sum().item())
                    pixel_slice_bounds = (p_start, p_end)

        for key, item in value.items():
            if key == "image_grid_thw" and "image_grid_thw" in sliced:
                continue
            if key == "pixel_values" and pixel_slice_bounds is not None:
                p_start, p_end = pixel_slice_bounds
                sliced[key] = item[p_start:p_end]
                continue
            sliced[key] = _slice_batch(item, start, end, batch_size)
        return sliced
    if isinstance(value, (list, tuple)) and len(value) == batch_size:
        return value[start:end]
    return value


def update_policy_microbatched(
    train_metrics,
    policy,
    batch,
    optimizer,
    grad_clip_norm,
    accelerator,
    lr_scheduler=None,
    lock=None,
    rabc_weights_provider=None,
    *,
    microbatch_size: int,
):
    """Weight uneven microbatches by sample count; clip and step only once."""
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be positive")
    if rabc_weights_provider is not None:
        raise ValueError("This VLA microbatch entrypoint does not support RA-BC weighting")
    if accelerator.gradient_accumulation_steps != 1:
        raise ValueError("Use --microbatch-size rather than external Accelerator gradient accumulation")
    batch_size = len(batch["action"])
    if batch_size < 1:
        raise ValueError("Cannot train on an empty batch")

    started = time.perf_counter()
    policy.train()
    total_loss = None
    diagnostics: dict[str, np.ndarray] = {}
    for start in range(0, batch_size, microbatch_size):
        end = min(start + microbatch_size, batch_size)
        weight = (end - start) / batch_size
        sync_context = accelerator.no_sync(policy) if end < batch_size else nullcontext()
        with sync_context:
            with accelerator.autocast():
                loss, output_dict = policy.forward(_slice_batch(batch, start, end, batch_size))
            accelerator.backward(loss * weight)
        detached_loss = loss.detach()
        if detached_loss.dtype in (torch.float16, torch.bfloat16):
            detached_loss = detached_loss.float()
        weighted_loss = detached_loss * weight
        total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
        for key, value in output_dict.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            array = np.asarray(value, dtype=np.float64)
            diagnostics[key] = diagnostics.get(key, np.zeros_like(array)) + array * weight

    if grad_clip_norm > 0:
        grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"))
    with lock if lock is not None else nullcontext():
        optimizer.step()
    optimizer.zero_grad()
    if lr_scheduler is not None:
        lr_scheduler.step()
    unwrapped = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
    if callable(getattr(unwrapped, "update", None)):
        unwrapped.update()

    train_metrics.loss = total_loss.item()
    train_metrics.grad_norm = float(grad_norm)
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - started
    return train_metrics, {key: value.tolist() for key, value in diagnostics.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--microbatch-size", type=int, required=True)
    args, training_args = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if args.microbatch_size < 1:
        parser.error("--microbatch-size must be positive")
    from evo_rlt.adapters.lerobot import register

    register()
    from lerobot.scripts import lerobot_train

    lerobot_train.update_policy = partial(
        update_policy_microbatched, microbatch_size=args.microbatch_size
    )
    logging.info("VLA microbatch size per GPU: %d", args.microbatch_size)
    sys.argv = [sys.argv[0], *training_args]
    lerobot_train.main()


if __name__ == "__main__":
    main()
