"""Check conditioning masks and frozen components on a loaded real Cosmos model."""

import argparse

import torch
from torch.utils.data import DataLoader

from cosmos_policy.datasets.b601_common import write_json
from cosmos_policy.datasets.b601_dataset import B601Dataset
from cosmos_policy.experiments.robot.b601.policy import B601Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    dataset = B601Dataset(args.data_dir, allow_synthetic=args.allow_synthetic)
    policy = B601Policy.from_bundle(args.bundle, allow_synthetic=args.allow_synthetic)
    model = policy.model
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    with torch.no_grad():
        model._normalize_video_databatch_inplace(batch)
        model._augment_image_dim_inplace(batch)
        _, latent, condition = model.get_data_and_condition(batch)
    masks = condition.condition_video_input_mask_B_C_T_H_W[:, 0, :, 0, 0].long().cpu()
    assert masks[0].nonzero().flatten().tolist() == [0, 1, 2, 3], masks
    assert masks[1].nonzero().flatten().tolist() == [0, 1, 2, 3, 4], masks
    assert latent.shape[2] == 9
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(name.startswith("net.") for name in trainable), list(trainable)[:10]
    assert not any(p.requires_grad for p in model.tokenizer.model.model.parameters())
    write_json(args.output, {"synthetic_engineering_test": dataset.manifest["synthetic"],
        "conditional_slots": [m.nonzero().flatten().tolist() for m in masks],
        "latent_shape": list(latent.shape), "trainable_parameters": sum(trainable.values()),
        "trainable_scope": "net only", "tokenizer_frozen": True,
        "independent_bundle_load": True, "future_observations_excluded_from_condition": True})
    print(args.output)


if __name__ == "__main__":
    main()
