"""Small-data B601 experiments using the native Cosmos Policy training entry point."""

import os
from copy import deepcopy

# Stable job names are defined here, alongside the experiment configuration.
# The launcher and registered native config read the same values.
B601_FINETUNE_JOBS = {
    "drawer": dict(project="cosmos_policy", group="cosmos_v2_finetune", name="cosmos_predict2_2b_b601_drawer"),
    "bowl": dict(project="cosmos_policy", group="cosmos_v2_finetune", name="cosmos_predict2_2b_b601_bowl"),
    "pen": dict(project="cosmos_policy", group="cosmos_v2_finetune", name="cosmos_predict2_2b_b601_pen"),
}


def finetune_job(task="drawer"):
    return dict(B601_FINETUNE_JOBS[task])


def register_b601_configs():
    from hydra.core.config_store import ConfigStore
    from torch.utils.data import DataLoader
    from cosmos_policy._src.imaginaire.lazy_config import LazyCall as L, LazyDict
    from cosmos_policy.datasets.b601_dataset import B601Dataset
    from cosmos_policy.config.b601_callbacks import B601Metrics
    from cosmos_policy.config.experiment.cosmos_policy_experiment_configs import cosmos_predict2_2b_480p_libero

    task = os.environ.get("B601_TASK", "drawer")
    cache = os.environ.get("B601_DATA_DIR", os.path.join(os.environ.get("BASE_DATASETS_DIR", "."), "B601-Cosmos-Policy/preprocessed", task))
    dataset = L(B601Dataset)(data_dir=cache, split="train", chunk_size=16,
                            allow_synthetic=os.environ.get("B601_ALLOW_SYNTHETIC", "0") == "1")
    # Replace the dataset object before Hydra composition; inheriting LIBERO's
    # dataset dictionary would leave unrelated constructor arguments behind.
    train = deepcopy(cosmos_predict2_2b_480p_libero)
    for item in train["defaults"]:
        if not isinstance(item, str) and "override /callbacks" in item:
            item["override /callbacks"] = ["basic", "long", "cluster_speed"]
    train["dataloader_train"] = L(DataLoader)(dataset=dataset, batch_size=1, drop_last=False,
        num_workers=0, persistent_workers=False, pin_memory=False, pin_memory_device="", timeout=0)
    train["trainer"].update(max_iter=1000, run_validation=False, logging_iter=1, grad_accum_iter=1)
    train["trainer"]["callbacks"]["b601_metrics"] = L(B601Metrics)()
    train["optimizer"]["lr"] = 1e-5
    train["scheduler"] = dict(cycle_lengths=[1000, 100000000000000], warm_up_steps=[50, 0],
        f_start=[0.01, 0.1], f_max=[1.0, 0.1], f_min=[0.1, 0.1])
    train["model"]["config"].update(mask_loss_for_action_future_state_prediction=True,
        mask_value_prediction_loss_for_policy_prediction=False, action_loss_multiplier=1)
    train["checkpoint"].update(save_iter=250, load_training_state=False)
    train["job"] = dict(group="b601_finetune", name="cosmos_predict2_2b_b601", wandb_mode="disabled")
    inference = LazyDict(dict(
        defaults=["/experiment/cosmos_predict2_2b_b601", "_self_"],
        trainer=dict(cudnn=dict(deterministic=True, benchmark=False)),
        model=dict(config=dict(sde=dict(sigma_max=80, sigma_min=4))),
        job=dict(group="b601_inference", name="cosmos_predict2_2b_b601__inference_only"),
    ))
    from cosmos_policy.config.b601_epoch_trainer import B601EpochTrainer
    epochs = deepcopy(train)
    epochs["trainer"]._set_flag("allow_objects", True)
    epochs["trainer"]["type"] = B601EpochTrainer
    epochs["trainer"].update(grad_accum_iter=1, seed=42)
    epochs["optimizer"]["lr"] = 3e-5
    epochs["dataloader_train"].update(num_workers=4, persistent_workers=True, pin_memory=True)
    epochs["model"]["config"].update(fsdp_shard_size=4)
    epochs["scheduler"] = dict(cycle_lengths=[10000, 100000000000000], warm_up_steps=[500, 0],
        f_start=[0.01, 0.1], f_max=[1.0, 0.1], f_min=[0.1, 0.1])
    cs = ConfigStore.instance()
    h800 = deepcopy(epochs)
    h800["optimizer"]["lr"] = 1e-4
    finetune = deepcopy(h800)
    finetune["job"].update(finetune_job(task))
    finetune["trainer"]["max_iter"] = 14980
    finetune["dataloader_train"]["batch_size"] = 32
    finetune["checkpoint"]["save_iter"] = 3745
    finetune["scheduler"] = dict(cycle_lengths=[14980, 100000000000000], warm_up_steps=[749, 0],
        f_start=[0.01, 0.1], f_max=[1.0, 0.1], f_min=[0.1, 0.1])
    for name, config in (("cosmos_predict2_2b_b601", train),
                         ("cosmos_predict2_2b_b601_epochs", epochs),
                         ("cosmos_predict2_2b_b601_h800", h800),
                         ("cosmos_predict2_2b_b601_finetune", finetune),
                         ("cosmos_predict2_2b_b601__inference_only", inference)):
        cs.store(group="experiment", package="_global_", name=name, node=config)
