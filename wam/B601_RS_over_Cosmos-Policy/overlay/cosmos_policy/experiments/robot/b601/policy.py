"""B601 action sampling and future prediction with explicit recorded command units."""

from dataclasses import dataclass
from functools import wraps
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch

from cosmos_policy.datasets.b601_common import denormalize, normalize, validate_stats


def deterministic_query(method):
    """Match native LIBERO inference seeding without leaving VAE seed resets enabled."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        from cosmos_policy.utils.utils import set_seed_everywhere
        previous = os.environ.get("DETERMINISTIC")
        os.environ["DETERMINISTIC"] = "true"
        set_seed_everywhere(kwargs.get("seed", 1))
        try:
            return method(self, *args, **kwargs)
        finally:
            if previous is None:
                os.environ.pop("DETERMINISTIC", None)
            else:
                os.environ["DETERMINISTIC"] = previous
    return wrapped


@dataclass
class B601InferenceConfig:
    ckpt_path: str
    config: str = "cosmos_predict2_2b_b601__inference_only"
    config_file: str = "cosmos_policy/config/config.py"
    suite: str = "b601"
    chunk_size: int = 16
    action_dim: int = 7
    proprio_dim: int = 7
    use_proprio: bool = True
    use_wrist_image: bool = True
    num_wrist_images: int = 1
    use_third_person_image: bool = True
    num_third_person_images: int = 1
    normalize_proprio: bool = True
    unnormalize_actions: bool = True
    flip_images: bool = False
    use_jpeg_compression: bool = False
    trained_with_image_aug: bool = False
    use_variance_scale: bool = False


class B601Policy:
    @classmethod
    def from_bundle(cls, directory, *, allow_synthetic=False):
        """Load an exported bundle without the raw dataset or training caches."""
        from cosmos_policy.datasets.b601_common import sha256_file
        from cosmos_policy.experiments.robot.cosmos_utils import get_model
        root = Path(directory).resolve()
        bundle = json.loads((root / "bundle.json").read_text())
        if bundle["synthetic_engineering_test"] and not allow_synthetic:
            raise ValueError("This bundle was trained on synthetic engineering fixtures")
        for name, digest in bundle["files_sha256"].items():
            path = (root / name).resolve()
            if root not in path.parents or sha256_file(path) != digest:
                raise ValueError(f"Bundle checksum mismatch: {name}")
        stats = json.loads((root / "dataset_statistics.json").read_text())
        with (root / "t5_embeddings.pkl").open("rb") as f:
            embeddings = pickle.load(f)
        config = B601InferenceConfig(str(root / "model.pt"))
        model, _ = get_model(config)
        return cls(model, stats, embeddings, config)

    def __init__(self, model, stats, embeddings, config):
        self.model, self.config = model, config
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in validate_stats(stats).items()}
        self.embeddings = embeddings
        if model.config.state_t != 9 or model.config.min_num_conditional_frames != 4:
            raise ValueError("B601 checkpoint must use 9 slots and 4 current-observation slots")

    @deterministic_query
    def predict(self, observation, task, *, seed=1, steps=5):
        from cosmos_policy.experiments.robot.cosmos_utils import get_action
        if task not in self.embeddings:
            raise KeyError(f"Task is absent from the frozen T5 cache: {task!r}")
        state = np.asarray(observation["proprio"])
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite 7-dimensional B601 state")
        embedding = torch.as_tensor(self.embeddings[task]).float().cpu().numpy()
        result = get_action(self.config, self.model, self.stats, observation, embedding,
            seed=seed, num_denoising_steps_action=steps, generate_future_state_and_value_in_parallel=False)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (16, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid generated B601 action chunk")
        result["actions"] = actions
        return result

    @torch.inference_mode()
    @deterministic_query
    def predict_future(self, action_result, action_chunk, *, seed=1, steps=1):
        """Use the supplied executed/ground-truth actions, without future observations."""
        from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
        from cosmos_policy.experiments.robot.cosmos_utils import (
            extract_action_chunk_from_latent_sequence, get_future_state_prediction,
        )
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.shape != (16, 7):
            raise ValueError("Future prediction requires a full [16,7] action chunk")
        data_batch = dict(action_result["data_batch"])
        latent = action_result["generated_latent"].clone()
        actions = torch.as_tensor(normalize(action_chunk, self.stats, "actions"), device=latent.device)[None]
        latent = replace_latent_with_action_chunk(latent, actions, data_batch["action_latent_idx"])
        idx = action_result["latent_indices"]
        future = get_future_state_prediction(self.config, self.model, data_batch, latent,
            action_result["orig_clean_latent_frames"], idx["future_proprio_latent_idx"],
            idx["future_wrist_image_latent_idx"], idx["future_wrist_image2_latent_idx"],
            idx["future_image_latent_idx"], idx["future_image2_latent_idx"],
            seed=seed, num_denoising_steps_future_state=steps)
        generated = future["future_state_samples_list"][-1]
        state = extract_action_chunk_from_latent_sequence(generated, (1, 7),
            data_batch["future_proprio_latent_idx"])[0, 0].float().cpu().numpy()
        future["future_proprio"] = denormalize(state, self.stats, "proprio")
        return future
