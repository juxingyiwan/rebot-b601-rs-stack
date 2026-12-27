"""Persist count-weighted B601 metrics; native callbacks own console logging."""

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from cosmos_policy._src.imaginaire.utils.callback import Callback


class B601Metrics(Callback):
    names = ("loss", "policy_action_l1", "world_future_proprio_l1",
             "world_future_primary_l1", "world_future_wrist_l1")
    keys = (None, "demo_sample_action_l1_loss", "world_model_sample_future_proprio_l1_loss",
            "world_model_sample_future_image_l1_loss", "world_model_sample_future_wrist_image_l1_loss")

    def __init__(self):
        super().__init__()
        self.total = None
        self.last_time = time.monotonic()
        self.lr = None
        self.peak_memory = 0

    def on_before_optimizer_step(self, model_ddp, optimizer, scheduler, grad_scaler, iteration=0):
        self.lr = float(optimizer.param_groups[0]["lr"])

    def on_training_step_batch_end(self, model, data_batch, output_batch, loss, iteration=0):
        if loss.device.type == "cuda":
            # Capture before the native DeviceMonitor resets peak counters.
            self.peak_memory = max(self.peak_memory, torch.cuda.max_memory_allocated())
        policy = (data_batch["rollout_data_mask"] == 0).sum().float()
        world = (data_batch["world_model_sample_mask"] == 1).sum().float()
        values = torch.stack([loss.detach().float()] + [output_batch[k].detach().float() for k in self.keys[1:]])
        counts = torch.stack([policy + world, policy, world, world, world]).to(values.device)
        finite = torch.isfinite(values)
        counts = torch.where(finite, counts, 0)
        sums = torch.where(finite, values, 0) * counts
        packed = torch.stack([sums, counts], dim=1)
        bad_loss = (~torch.isfinite(loss.detach())).float().reshape(1, 1)
        packed = torch.cat([packed, bad_loss.expand(1, 2)], dim=0)
        self.total = packed if self.total is None else self.total + packed

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        # Never condition communication on the presence of a local sample type.
        # Microbatch=1 routinely gives policy-only and world-only ranks.
        totals, self.total = self.total, None
        if dist.is_initialized():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        rows = totals.cpu().tolist()
        if rows[-1][0]:
            raise FloatingPointError(f"Nonfinite training loss at optimizer update {iteration}")
        now = time.monotonic()
        record = {"iteration": iteration, "seconds": now - self.last_time, "lr": self.lr,
                  "policy_examples": int(rows[1][1]), "world_examples": int(rows[2][1]),
                  **{name: value / count if count else None for name, (value, count) in zip(self.names, rows)}}
        self.last_time = now
        if totals.device.type == "cuda":
            memory = torch.tensor(self.peak_memory, device=totals.device, dtype=torch.int64)
            if dist.is_initialized():
                dist.all_reduce(memory, op=dist.ReduceOp.MAX)
            record["peak_gpu_memory_bytes"] = int(memory.item())
            record["peak_gpu_memory_scope"] = "max_across_ranks"
        # Epoch launchers save an explicit contract before the first update.
        contract_path = Path(self.config.job.path_local) / "epoch_contract.json"
        if not hasattr(self, "epoch_contract"):
            self.epoch_contract = json.loads(contract_path.read_text()) if contract_path.is_file() else None
        if self.epoch_contract:
            updates = self.epoch_contract["updates_per_epoch"]
            record["epoch_progress"] = iteration / updates
            record["updates_per_epoch"] = updates
        if os.environ.get("B601_SMOKE") == "1" and "__key__" in data_batch:
            keys = data_batch["__key__"].detach().cpu().tolist()
            gathered = [None] * dist.get_world_size() if dist.is_initialized() else [keys]
            if dist.is_initialized():
                dist.all_gather_object(gathered, keys)
            record["sample_keys_by_rank"] = gathered
        if not dist.is_initialized() or dist.get_rank() == 0:
            path = Path(self.config.job.path_local) / "metrics.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
