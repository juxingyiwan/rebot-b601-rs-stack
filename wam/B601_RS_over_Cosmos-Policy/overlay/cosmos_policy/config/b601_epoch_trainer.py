"""Use optimizer-step stopping with deterministic data traversal and resume contracts."""

import json
import os
from pathlib import Path

import torch.distributed as dist
from torch.utils.data import DataLoader

from cosmos_policy._src.imaginaire.trainer import ImaginaireTrainer
from cosmos_policy._src.imaginaire.utils import log
from cosmos_policy.datasets.b601_common import sha256_file, write_json
from cosmos_policy.datasets.b601_epoch_loader import EpochBatchSampler


def check_resume_contract(saved, requested):
    """Permit a longer run while preserving the data order and optimizer schedule."""
    if type(requested["max_iter"]) is not int or requested["max_iter"] < saved["max_iter"]:
        raise ValueError("Resume max_iter may only stay unchanged or increase")
    # DCP can reshard model/optimizer states; preserve the global batch and epoch offset.
    for key in ("batch_size_per_gpu", "world_size"):
        if type(requested[key]) is not int or requested[key] < 1:
            raise ValueError(f"Resume contract changed: invalid {key}")
    if saved["batch_size_per_gpu"] * saved["world_size"] != requested["batch_size_per_gpu"] * requested["world_size"]:
        raise ValueError("Resume contract changed: effective global batch size")
    mutable = {"max_iter", "epochs", "world_size", "batch_size_per_gpu"}
    if ({k: v for k, v in saved.items() if k not in mutable}
            != {k: v for k, v in requested.items() if k not in mutable}):
        raise ValueError("Resume contract changed; preserve dataset, global batch, updates per epoch and LR schedule")


class B601EpochTrainer(ImaginaireTrainer):
    def __init__(self, config):
        self.contract_path = Path(config.job.path_local) / "epoch_contract.json"
        self.previous_contract = (json.loads(self.contract_path.read_text())
                                  if self.contract_path.exists() else None)
        super().__init__(config)

    def train(self, model, dataloader_train, dataloader_val):
        if self.config.trainer.grad_accum_iter != 1:
            raise ValueError("Step mode uses one optimizer update per batch; set grad_accum_iter=1")
        loader = dataloader_train
        loader.sampler.seed = int(self.config.trainer.seed)
        sampler = EpochBatchSampler(loader.sampler, loader.batch_size, loader.drop_last)
        prepared = loader.dataset.data_dir
        contract = {
            "schema_version": 1, "manifest_sha256": sha256_file(prepared / "manifest.json"),
            "data_dir": str(prepared.resolve()), "train_episodes": [e["episode_index"] for e in loader.dataset.episodes],
            "dataset_samples": len(loader.dataset), "world_size": dist.get_world_size(),
            "batch_size_per_gpu": loader.batch_size, "drop_last": loader.drop_last,
            "updates_per_epoch": len(sampler), "max_iter": int(self.config.trainer.max_iter),
            "epochs": int(self.config.trainer.max_iter) / len(sampler),
            "sampler_seed": loader.sampler.seed, "grad_accum_iter": 1,
            "optimizer_lr": float(self.config.optimizer.lr),
            "scheduler": {k: list(self.config.scheduler[k]) for k in
                ("cycle_lengths", "warm_up_steps", "f_start", "f_max", "f_min")},
            "probe_only": os.environ.get("B601_PROBE", "0") == "1",
            "smoke_only": os.environ.get("B601_SMOKE", "0") == "1",
        }
        if contract["smoke_only"] and not 1 <= contract["max_iter"] <= 16:
            raise ValueError("Smoke checks are limited to 1-16 optimizer updates")
        if contract["max_iter"] < 1:
            raise ValueError("max_iter must be a positive optimizer step count")
        if self.previous_contract is not None:
            check_resume_contract(self.previous_contract, contract)
        if dist.get_rank() == 0:
            write_json(self.contract_path, contract)
        dist.barrier()
        epoch_loader = DataLoader(loader.dataset, batch_sampler=sampler, num_workers=loader.num_workers,
            persistent_workers=loader.persistent_workers, pin_memory=loader.pin_memory,
            timeout=loader.timeout, collate_fn=loader.collate_fn,
            worker_init_fn=loader.worker_init_fn, generator=loader.generator)
        load_original = self.checkpointer.load
        save_original = self.checkpointer.save

        def load_and_resume(*args, **kwargs):
            resume_keys, checkpoint_path = self.checkpointer.keys_to_resume_during_load()
            if "trainer" in resume_keys and checkpoint_path:
                source_contract = Path(checkpoint_path).parent.parent / "epoch_contract.json"
                if not source_contract.is_file():
                    raise ValueError("Checkpoint resume requires a B601 data and schedule contract")
                check_resume_contract(json.loads(source_contract.read_text()), contract)
            iteration = load_original(*args, **kwargs)
            sampler.resume(iteration)
            log.info(f"Data loader restored at iteration {iteration}: "
                     f"epoch={sampler.epoch}, batch_offset={sampler.batch_offset}")
            return iteration

        self.checkpointer.load = load_and_resume
        if contract["probe_only"]:
            # Memory probes are throwaway measurements, never training checkpoints.
            self.checkpointer.save = lambda *args, **kwargs: None
        try:
            super().train(model, epoch_loader, dataloader_val)
        finally:
            self.checkpointer.load = load_original
            self.checkpointer.save = save_original
