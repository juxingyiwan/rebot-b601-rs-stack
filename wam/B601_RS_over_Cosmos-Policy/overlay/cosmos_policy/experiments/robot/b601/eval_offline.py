"""Evaluate sampled B601 actions and action-conditioned futures; never sends commands."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cosmos_policy.datasets.b601_common import denormalize, write_json
from cosmos_policy.datasets.b601_dataset import B601Dataset
from cosmos_policy.experiments.robot.b601.policy import B601InferenceConfig, B601Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["train", "val"], default="val")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--windows-per-episode", type=int, help="Cover every selected episode with this many evenly spaced windows")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--action-steps", type=int, default=5)
    p.add_argument("--future-steps", type=int, default=1)
    p.add_argument("--repeat-check", action="store_true")
    p.add_argument("--reference-output", help="Compare against a prior process using the same checkpoint/seed")
    p.add_argument("--allow-synthetic", action="store_true")
    p.add_argument("--episode-ids", nargs="+", type=int, help="Restrict evaluation to episode IDs within the selected split")
    p.add_argument("--initialize-from-base", action="store_true",
                   help="Evaluate Video2World with the same EMA-to-regular initialization as training")
    args = p.parse_args()
    if min(args.samples, args.action_steps, args.future_steps) < 1:
        p.error("Sample and sampling step counts must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    dataset = B601Dataset(args.data_dir, split=args.split, sample_mode="policy", allow_synthetic=args.allow_synthetic,
                         episode_ids=args.episode_ids)
    from cosmos_policy.experiments.robot.cosmos_utils import get_model
    config = B601InferenceConfig(args.checkpoint)
    if args.initialize_from_base:
        from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint
        model, _ = load_model_from_checkpoint(experiment_name=config.config,
            s3_checkpoint_dir=config.ckpt_path, config_file=config.config_file, load_ema_to_reg=True)
        model = model.eval().cuda()
    else:
        model, _ = get_model(config)
    policy = B601Policy(model, dataset.stats, dataset.embeddings, config)
    if args.windows_per_episode is not None:
        if args.windows_per_episode < 1:
            p.error("windows-per-episode must be positive")
        selected, offset = [], 0
        for episode in dataset.episodes:
            count = episode["length"] - dataset.chunk_size
            selected.extend((offset + np.linspace(0, count - 1, min(args.windows_per_episode, count), dtype=int)).tolist())
            offset += count
        indices = np.asarray(selected, dtype=int)
    else:
        indices = np.linspace(0, len(dataset) - 1, min(args.samples, len(dataset)), dtype=int)
    records, action_errors, normalized_errors, proprio_errors, image_errors = [], [], [], [], []
    for idx in indices:
        sample = dataset[int(idx)]
        episode, t = dataset.windows[int(idx)]
        raw, meta = dataset.load_episode(episode), dataset.episodes[episode]
        observation = {"primary_image": raw["primary"][t], "wrist_image": raw["wrist"][t],
                       "proprio": raw["proprio"][t]}
        torch.cuda.synchronize()
        start = time.monotonic()
        result = policy.predict(observation, meta["task"], seed=args.seed, steps=args.action_steps)
        torch.cuda.synchronize()
        action_seconds = time.monotonic() - start
        # The native model normalizes its video batch in-place; compare the
        # conditioning image data returned before that mutation instead.
        expected_images = np.stack([raw["wrist"][t], raw["primary"][t]])
        np.testing.assert_array_equal(result["all_camera_images"], expected_images)
        np.testing.assert_allclose(result["proprio"], sample["proprio"], atol=1e-6)
        if args.repeat_check:
            repeat = policy.predict(observation, meta["task"], seed=args.seed, steps=args.action_steps)
            np.testing.assert_allclose(result["actions"], repeat["actions"], atol=1e-5, rtol=1e-5)
            del repeat
        target_actions = np.asarray(raw["actions"][t:t + 16])
        action_errors.append(np.abs(result["actions"] - target_actions).mean(axis=0))
        from cosmos_policy.datasets.b601_common import normalize
        normalized_errors.append(np.abs(normalize(result["actions"], dataset.stats, "actions") - sample["actions"]).mean(axis=0))
        start = time.monotonic()
        future = policy.predict_future(result, target_actions, seed=args.seed, steps=args.future_steps)
        torch.cuda.synchronize()
        future_seconds = time.monotonic() - start
        proprio_errors.append(np.abs(future["future_proprio"] - raw["proprio"][t + 16]))
        if args.reference_output:
            reference = np.load(Path(args.reference_output) / f"window_{idx:06d}.npz")
            np.testing.assert_array_equal(reference["target_actions"], target_actions)
            np.testing.assert_allclose(result["actions"], reference["actions"], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(future["future_proprio"], reference["future_proprio"], atol=1e-5, rtol=1e-5)
        current_image_errors = {}
        for name, key in (("primary", "future_image"), ("wrist", "future_wrist_image")):
            prediction = future["future_image_predictions"][key]
            target = raw[name][t + 16]
            if args.reference_output:
                reference_png = Path(args.reference_output) / f"window_{idx:06d}_{name}_target_prediction.png"
                reference_image = np.asarray(Image.open(reference_png))
                np.testing.assert_array_equal(reference_image[:, :224], target)
                np.testing.assert_array_equal(reference_image[:, 224:], prediction)
            current_image_errors[name] = float(np.abs(prediction.astype(float) - target.astype(float)).mean() / 255)
            Image.fromarray(np.concatenate([target, prediction], axis=1)).save(output / f"window_{idx:06d}_{name}_target_prediction.png")
        image_errors.append(current_image_errors)
        np.savez(output / f"window_{idx:06d}.npz", actions=result["actions"], target_actions=target_actions,
                 future_proprio=future["future_proprio"], target_proprio=raw["proprio"][t + 16])
        records.append({"episode_index": meta["episode_index"], "frame_index": t, "seed": args.seed,
                        "action_seconds": action_seconds, "future_seconds": future_seconds})
        del result, future
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "data_dir": str(Path(args.data_dir).resolve()),
              "synthetic_engineering_test": dataset.manifest["synthetic"], "split": args.split,
              "episode_ids": [e["episode_index"] for e in dataset.episodes],
              "evaluated_episode_ids": sorted({w["episode_index"] for w in records}),
              "windows_per_episode": args.windows_per_episode,
              "base_initialization": args.initialize_from_base,
              "independent_validation": dataset.manifest["independent_validation"] and args.split == "val",
              "action_mae_per_joint": np.mean(action_errors, axis=0).tolist(),
              "normalized_action_mae_per_joint": np.mean(normalized_errors, axis=0).tolist(),
              "future_proprio_mae_per_joint": np.mean(proprio_errors, axis=0).tolist(),
              "future_image_mae_0_1": {k: float(np.mean([x[k] for x in image_errors])) for k in ("primary", "wrist")},
              "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(), "windows": records,
              "sampling": {"action_steps": args.action_steps, "future_steps": args.future_steps, "seed": args.seed},
              "input_consistency_passed": True, "same_process_repeat_check": args.repeat_check,
              "cross_process_reference": args.reference_output}
    if args.reference_output:
        report["cross_process_outputs_checked"] = ["actions", "future_proprio", "future_images"]
    write_json(output / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
