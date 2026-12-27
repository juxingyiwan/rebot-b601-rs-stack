"""Fail before allocating model memory if the prepared B601 data contract is invalid."""

import argparse
import os

import torch
from torch.utils.data import DataLoader, DistributedSampler

from cosmos_policy._src.imaginaire.utils import log
from cosmos_policy.datasets.b601_dataset import B601Dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if min(args.world_size, args.batch_size) < 1:
        parser.error("World size and batch size must be positive")
    dataset = B601Dataset(args.data_dir, allow_synthetic=os.environ.get("B601_ALLOW_SYNTHETIC", "0") == "1")
    counts = []
    for rank in range(args.world_size):
        sampler = DistributedSampler(dataset, num_replicas=args.world_size, rank=rank, shuffle=False)
        loader = DataLoader(dataset, sampler=sampler, batch_size=args.batch_size, drop_last=False, num_workers=0)
        if len(loader) == 0:
            raise ValueError(f"Rank {rank} has no batches")
        counts.append(len(loader))
    batch = next(iter(DataLoader(dataset, batch_size=min(2, len(dataset)), num_workers=0)))
    for key in ("actions", "proprio", "future_proprio", "t5_text_embeddings"):
        if not torch.isfinite(batch[key]).all():
            raise ValueError(f"Nonfinite {key}")
    log.info(f"Data preflight passed: complete_windows={len(dataset.windows)}, "
             f"samples={len(dataset)}, batches_per_rank={counts}, "
             f"synthetic_engineering_test={dataset.manifest['synthetic']}")
    log.info(f"Batch shapes: video={list(batch['video'].shape)}, "
             f"text={list(batch['t5_text_embeddings'].shape)}")


if __name__ == "__main__":
    main()
