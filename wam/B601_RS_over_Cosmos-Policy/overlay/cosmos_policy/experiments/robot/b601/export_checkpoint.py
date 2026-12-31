"""Export normal model weights plus their data/inference contract into a new directory."""

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from cosmos_policy.datasets.b601_common import PREPROCESS, sha256_file, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-config", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    source, output, data = Path(args.checkpoint).resolve(), Path(args.output).resolve(), Path(args.data_dir).resolve()
    for name in ("manifest.json", "dataset_statistics.json", "dataset_statistics_post_norm.json", "t5_embeddings.pkl"):
        if not (data / name).is_file():
            raise FileNotFoundError(data / name)
    if not Path(args.train_config).is_file():
        raise FileNotFoundError(args.train_config)
    output.mkdir(parents=True, exist_ok=False)
    if source.is_dir():
        model_dir = source if (source / ".metadata").is_file() else source / "model"
        if not (model_dir / ".metadata").is_file():
            raise ValueError(f"No completed distcp model metadata: {model_dir}")
        subprocess.run([sys.executable, "conda_scripts/convert_distcp_to_pt.py", str(model_dir), str(output), "--no-ema"], check=True)
    else:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        if not any(k.startswith("net.") for k in state):
            raise ValueError("Expected Cosmos model state with net.* keys")
        torch.save(state, output / "model.pt")
        del checkpoint, state
    for name in ("manifest.json", "dataset_statistics.json", "dataset_statistics_post_norm.json", "t5_embeddings.pkl"):
        shutil.copy2(data / name, output / name)
    for name in ("preparation_report.json", "text_cache.json"):
        if (data / name).is_file():
            shutil.copy2(data / name, output / name)
    shutil.copy2(args.train_config, output / "train_config.yaml")
    write_json(output / "inference_config.json", {"config": "cosmos_predict2_2b_b601__inference_only",
        "suite": "b601", "chunk_size": 16, "action_dim": 7, "proprio_dim": 7,
        "preprocess": PREPROCESS, "value_planning": False, "sigma_max": 80, "sigma_min": 4,
        "action_steps": 5, "future_steps": 1, "seed": 1, "use_variance_scale": False,
        "is_negative_prompt": False, "deterministic_inference": True,
        "cudnn_deterministic": True, "cudnn_benchmark": False})
    # Version strings only: do not export environment variables or package URLs.
    write_json(output / "runtime_versions.json", {
        "python": sys.version, "platform": platform.platform(),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
                     if d.metadata.get("Name")},
    })
    from cosmos_policy._src.imaginaire.utils.checkpoint_db import get_checkpoint_path
    vae = get_checkpoint_path("hf://nvidia/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth")
    git = subprocess.run(["git", "rev-parse", "HEAD"], text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    changes = subprocess.run(["git", "diff", "--", "cosmos_policy/constants.py",
        "cosmos_policy/experiments/robot/cosmos_utils.py", "cosmos_policy/config/experiment/cosmos_policy_experiment_configs.py"],
        stdout=subprocess.PIPE, check=True).stdout
    (output / "tracked_changes.patch").write_bytes(changes)
    # Include the new untracked adapter modules so the package does not depend on
    # these changes having been committed in the user's shared working tree.
    adapter_paths = [*Path("cosmos_policy/datasets").glob("*b601*.py"), Path("cosmos_policy/config/experiment/b601.py"),
                     *Path("cosmos_policy/experiments/robot/b601").glob("*.py"),
                     *Path("conda_scripts").glob("*b601*"), *Path("tests/robot").glob("test_b601*.py"),
                     Path("docs/B601_FINETUNING.md"), Path("cosmos_policy/config/b601_callbacks.py"),
                     Path("cosmos_policy/config/b601_epoch_trainer.py")]
    for path in adapter_paths:
        if not path.is_file():
            continue
        target = output / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = json.loads((data / "manifest.json").read_text())
    import yaml
    training = yaml.safe_load(Path(args.train_config).read_text())
    initial = training.get("checkpoint", {}).get("load_path")
    initial_path = Path(get_checkpoint_path(initial)) if initial else None
    write_json(output / "bundle.json", {"source_checkpoint": str(source), "git_head": git,
        "synthetic_engineering_test": manifest["synthetic"], "torch": torch.__version__, "cuda": torch.version.cuda,
        "initial_weights": {"path": str(initial_path), "sha256": sha256_file(initial_path)}
            if initial_path and initial_path.is_file() else {"configured_path": initial},
        "vae_external_path": str(vae), "vae_sha256": sha256_file(vae),
        "files_sha256": {str(p.relative_to(output)): sha256_file(p) for p in output.rglob("*") if p.is_file()}})
    print(output)


if __name__ == "__main__":
    main()
