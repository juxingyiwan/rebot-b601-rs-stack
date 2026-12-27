"""Memory-mapped prepared B601 episodes; paired policy/world samples, no value labels."""

import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cosmos_policy.datasets.b601_common import (
    CHUNK_SIZE, JOINT_NAMES, LATENT_INDICES, PREPROCESS, build_video, normalize,
    sha256_file, validate_stats,
)


class B601Dataset(Dataset):
    def __init__(self, data_dir, split="train", t5_text_embeddings_path="", chunk_size=CHUNK_SIZE,
                 allow_synthetic=False, sample_mode="mixed", episode_ids=None):
        self.data_dir = Path(data_dir)
        self.manifest = json.loads((self.data_dir / "manifest.json").read_text())
        if self.manifest["synthetic"] and not allow_synthetic:
            raise ValueError("Synthetic engineering fixtures require explicit allow_synthetic=True")
        if self.manifest["schema_version"] != 1 or self.manifest["joint_names"] != JOINT_NAMES:
            raise ValueError("Unsupported B601 dataset contract")
        if self.manifest["preprocess"] != PREPROCESS:
            raise ValueError("Prepared images do not match the B601 inference preprocessing contract")
        if chunk_size != CHUNK_SIZE or self.manifest["chunk_size"] != chunk_size:
            raise ValueError("Training/inference chunk_size must both be 16")
        if split not in ("train", "val", "all") or sample_mode not in ("mixed", "policy", "world"):
            raise ValueError("Invalid split/sample mode")
        self.chunk_size, self.sample_mode = chunk_size, sample_mode
        for name, digest in self.manifest["statistics_sha256"].items():
            if sha256_file(self.data_dir / name) != digest:
                raise ValueError(f"Statistics fingerprint mismatch: {name}")
        self.stats = validate_stats(json.loads((self.data_dir / "dataset_statistics.json").read_text()))
        validate_stats(json.loads((self.data_dir / "dataset_statistics_post_norm.json").read_text()))
        self.episodes = [e for e in self.manifest["episodes"] if split == "all" or e["split"] == split]
        if episode_ids is not None:
            selected = {int(eid) for eid in episode_ids}
            available = {e["episode_index"] for e in self.episodes}
            if not selected or not selected.issubset(available):
                raise ValueError(f"Requested episode IDs are absent from {split}: {selected - available}")
            self.episodes = [e for e in self.episodes if e["episode_index"] in selected]
        self.windows = [(i, t) for i, e in enumerate(self.episodes) for t in range(e["length"] - chunk_size)]
        if not self.windows:
            raise ValueError(f"No complete windows in B601 {split} split; refusing an empty DataLoader")
        embedding_path = Path(t5_text_embeddings_path) if t5_text_embeddings_path else self.data_dir / "t5_embeddings.pkl"
        with embedding_path.open("rb") as f:
            self.embeddings = pickle.load(f)
        for e in self.episodes:
            x = torch.as_tensor(self.embeddings[e["task"]]).squeeze(0)
            if x.ndim != 2 or x.shape[0] != 512 or not torch.isfinite(x).all():
                raise ValueError(f"Invalid T5 embedding for {e['task']!r}: {x.shape}")
            self.embeddings[e["task"]] = x.to(dtype=torch.bfloat16, device="cpu")

    @lru_cache(maxsize=4)
    def load_episode(self, index):
        e = self.episodes[index]
        path = (self.data_dir / e["cache"]).resolve()
        if self.data_dir.resolve() not in path.parents:
            raise ValueError("Cache path escapes dataset")
        result = {k: np.load(path / f"{k}.npy", mmap_mode="r", allow_pickle=False)
                  for k in ("actions", "proprio", "primary", "wrist", "timestamps")}
        for k in ("actions", "proprio"):
            if result[k].shape != (e["length"], 7):
                raise ValueError(f"Corrupt {k} cache")
        for k in ("primary", "wrist"):
            if result[k].shape != (e["length"], 224, 224, 3) or result[k].dtype != np.uint8:
                raise ValueError(f"Corrupt {k} cache")
        return result

    def __len__(self):
        return len(self.windows) * (2 if self.sample_mode == "mixed" else 1)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        world = index % 2 if self.sample_mode == "mixed" else int(self.sample_mode == "world")
        window = index // 2 if self.sample_mode == "mixed" else index
        episode, t = self.windows[window]
        data, meta = self.load_episode(episode), self.episodes[episode]
        future = t + self.chunk_size
        actions = normalize(data["actions"][t:future], self.stats, "actions")
        video = build_video(data["primary"][t], data["wrist"][t], data["primary"][future], data["wrist"][future])
        return {
            "video": torch.from_numpy(video), "actions": actions,
            "proprio": normalize(data["proprio"][t], self.stats, "proprio"),
            "future_proprio": normalize(data["proprio"][future], self.stats, "proprio"),
            "t5_text_embeddings": self.embeddings[meta["task"]],
            "t5_text_mask": torch.ones(512, dtype=torch.int64), "fps": 16,
            "padding_mask": torch.zeros(1, 224, 224), "image_size": torch.full((4,), 224.0),
            "__key__": index, "rollout_data_mask": world, "world_model_sample_mask": world,
            "rollout_data_success_mask": 0, "value_function_sample_mask": 0,
            "global_rollout_idx": -1, "value_function_return": np.float32(0),
            "next_action_chunk": np.zeros_like(actions), "next_value_function_return": np.float32(0),
            **LATENT_INDICES,
        }
