"""Precompute exact task strings before starting distributed B601 training."""

import argparse
import json
import pickle
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--reuse-cache", help="Existing T5 cache directory with matching task text and checksum metadata")
    args = p.parse_args()
    root = Path(args.data_dir)
    output = root / "t5_embeddings.pkl"
    if output.exists():
        raise FileExistsError(f"Text cache already exists: {output}")
    manifest = json.loads((root / "manifest.json").read_text())
    tasks = sorted({e["task"] for e in manifest["episodes"]})
    from cosmos_policy.datasets.b601_common import sha256_file, write_json
    import torch
    reused = None
    if args.reuse_cache:
        reused = Path(args.reuse_cache).resolve()
        metadata = json.loads((reused / "text_cache.json").read_text())
        cached_file = reused / "t5_embeddings.pkl"
        if metadata["encoder"] != "google-t5/t5-11b" or sha256_file(cached_file) != metadata["sha256"]:
            raise ValueError("T5 cache encoder/checksum mismatch")
        with cached_file.open("rb") as f:
            cached = pickle.load(f)
        if not set(tasks).issubset(cached):
            raise ValueError("Requested task text is not present in the reusable T5 cache")
        embeddings = {task: cached[task] for task in tasks}
    else:
        from cosmos_policy.datasets.t5_embedding_utils import generate_t5_embeddings
        embeddings = generate_t5_embeddings(tasks)
    for task, tensor in embeddings.items():
        if tensor.ndim != 3 or tensor.shape[:2] != (1, 512) or not torch.isfinite(tensor).all():
            raise ValueError(f"Unexpected T5 shape: {tensor.shape}")
    with output.with_suffix(".tmp").open("wb") as f:
        pickle.dump(embeddings, f)
    output.with_suffix(".tmp").replace(output)
    write_json(root / "text_cache.json", {"encoder": "google-t5/t5-11b", "tasks": tasks,
               "shapes": {k: list(v.shape) for k, v in embeddings.items()}, "sha256": sha256_file(output),
               "reused_from": str(reused) if reused else None})
    print(output)


if __name__ == "__main__":
    main()
