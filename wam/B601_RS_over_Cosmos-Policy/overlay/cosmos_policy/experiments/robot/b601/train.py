"""B601 launch configuration; model training stays in cosmos_policy.scripts.train."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

from cosmos_policy._src.imaginaire.utils import log
from cosmos_policy.datasets.b601_common import write_json as write
from cosmos_policy.config.experiment.b601 import finetune_job

TASKS = {
    "drawer": "Grasp the cube into the closed top drawer",
    "bowl": "Grasp the cube to the bowl",
    "pen": "Grasp the pen to the box",
}


def job_settings(task="drawer", name=None, subdir=None):
    job = finetune_job(task)
    if name:
        job["name"] = name
    # Internal checks/probes stay inside this job's directory.
    if subdir:
        parent, _, leaf = subdir.rpartition("/")
        job["group"] = "/".join(x for x in (job["group"], job["name"], parent) if x)
        job["name"] = leaf
    return job


def run_directory(output, task="drawer", name=None, subdir=None):
    job = job_settings(task, name, subdir)
    return Path(output) / job["project"] / job["group"] / job["name"]


def check_existing_run(run, resume=False, dryrun=False):
    if dryrun:
        return
    if resume:
        if not (run / "training_plan.json").is_file():
            raise FileNotFoundError(
                f"Cannot resume: training_plan.json is missing in {run}. "
                "For a new run, set RESUME=0 or pass --no-resume.")
        latest = run / "checkpoints/latest_checkpoint.txt"
        checkpoint = latest.read_text().strip() if latest.is_file() else ""
        if not checkpoint or not (latest.parent / checkpoint).exists():
            raise FileNotFoundError(
                f"Cannot resume: no saved checkpoint in {run}. Logs alone cannot restore training. "
                "Move the old run directory aside, then start with RESUME=0 or --no-resume.")
    # Checks alone never prevent a subsequent real launch using the same config name.
    if not resume and any((run / p).exists() for p in
                                        ("training_plan.json", "checkpoints", "metrics.jsonl", "config.yaml")):
        raise FileExistsError(
            f"Existing training run: {run}. Use --resume only if a checkpoint was saved; "
            "to start over, move this directory aside and use RESUME=0 or --no-resume.")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def step_plan(manifest, batch, max_steps=14980, world_size=4, learning_rate=1e-4,
              warmup_steps=None, checkpoint_steps=None, num_workers=4,
              checkpoint_keep=4, logging_steps=10, seed=42, weight_decay=.1,
              adam_beta1=.9, adam_beta2=.99, adam_eps=1e-8, grad_clip=1.,
              lr_start_factor=.01, lr_end_factor=.1, checkpoint_path=None, scheduler_decay_steps=None):
    if min(batch, max_steps, world_size) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0 or num_workers < 0:
        raise ValueError("Invalid training parameters")
    train = [e for e in manifest["episodes"] if e["split"] == "train"]
    val = [e for e in manifest["episodes"] if e["split"] == "val"]
    ids = [e["episode_index"] for e in manifest["episodes"]]
    if len(ids) != len(set(ids)) or not train or not val or len(train)+len(val) != len(ids):
        raise ValueError("Expected unique episodes with nonempty train and val splits")
    windows = sum(e["length"] - manifest["chunk_size"] for e in train)
    if any(e["length"] <= manifest["chunk_size"] for e in train):
        raise ValueError("Training episode has no complete windows")
    warmup = round(max_steps * .05) if warmup_steps is None else warmup_steps
    interval = math.ceil(max_steps / 4) if checkpoint_steps is None else checkpoint_steps
    decay_steps = max_steps if scheduler_decay_steps is None else scheduler_decay_steps
    if not 0 <= warmup < decay_steps <= max_steps or interval < 1:
        raise ValueError("Invalid warmup or checkpoint interval")
    values = (weight_decay, adam_beta1, adam_beta2, adam_eps, grad_clip, lr_start_factor, lr_end_factor)
    if (not all(math.isfinite(x) for x in values) or weight_decay < 0
            or not 0 <= adam_beta1 < 1 or not 0 <= adam_beta2 < 1
            or min(adam_eps, grad_clip, lr_start_factor, lr_end_factor) <= 0
            or max(lr_start_factor, lr_end_factor) > 1
            or logging_steps < 1 or not 0 <= seed < 2**32):
        raise ValueError("Invalid optimizer, scheduler, seed or retention parameters")
    return dict(max_steps=max_steps, max_iter=max_steps, scheduler_decay_steps=decay_steps, batch_size_per_gpu=batch,
                effective_full_batch_size=batch*world_size, world_size=world_size,
                learning_rate=learning_rate, warmup_steps=warmup, checkpoint_steps=interval,
                num_workers=num_workers, checkpoint_keep=checkpoint_keep, logging_steps=logging_steps,
                seed=seed, weight_decay=weight_decay, adam_beta1=adam_beta1, adam_beta2=adam_beta2,
                adam_eps=adam_eps, grad_clip=grad_clip, lr_start_factor=lr_start_factor,
                lr_end_factor=lr_end_factor, checkpoint_path=checkpoint_path,
                train_windows=windows, mixed_samples_per_epoch=windows*2,
                updates_per_epoch=math.ceil(math.ceil(windows*2/world_size)/batch),
                train_episode_ids=sorted(e["episode_index"] for e in train),
                validation_episode_ids=sorted(e["episode_index"] for e in val))


def command(plan, name=None, probe=False, dryrun=False, subdir=None):
    total = plan["max_steps"]
    decay_steps = plan.get("scheduler_decay_steps", total)
    job = job_settings(plan.get("task", "drawer"), name, subdir)
    overrides = ["experiment=cosmos_predict2_2b_b601_finetune",
        *[f"job.{key}={value}" for key, value in job.items()],
        f"optimizer.lr={plan['learning_rate']}", f"model.config.fsdp_shard_size={plan['world_size']}",
        f"dataloader_train.batch_size={plan['batch_size_per_gpu']}",
        f"dataloader_train.num_workers={plan['num_workers']}",
        f"dataloader_train.persistent_workers={str(plan['num_workers'] > 0).lower()}",
        f"trainer.max_iter={12 if probe else total}", "trainer.grad_accum_iter=1",
        f"trainer.logging_iter={plan['logging_steps']}", f"trainer.seed={plan['seed']}",
        f"optimizer.weight_decay={plan['weight_decay']}",
        f"optimizer.betas=[{plan['adam_beta1']},{plan['adam_beta2']}]", f"optimizer.eps={plan['adam_eps']}",
        f"trainer.callbacks.grad_clip.clip_norm={plan['grad_clip']}",
        f"scheduler.cycle_lengths=[{decay_steps},100000000000000]",
        f"scheduler.warm_up_steps=[{plan['warmup_steps']},0]",
        f"scheduler.f_start=[{plan['lr_start_factor']},{plan['lr_end_factor']}]",
        f"scheduler.f_max=[1,{plan['lr_end_factor']}]",
        f"scheduler.f_min=[{plan['lr_end_factor']},{plan['lr_end_factor']}]",
        f"checkpoint.save_iter={12 if probe else plan['checkpoint_steps']}",
        f"checkpoint.max_to_keep={plan['checkpoint_keep']}", "checkpoint.dcp_async_mode_enabled=false",
        # Eager tokenizer avoids Triton subprocess permission failures on changing batch shapes.
        "trainer.callbacks.compile_tokenizer.enabled=false"]
    if plan['checkpoint_path']:
        overrides.append("checkpoint.load_path=" + json.dumps(plan['checkpoint_path']))
    prefix = [sys.executable]
    if not dryrun:
        prefix += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={plan['world_size']}"]
    return prefix + ["-m", "cosmos_policy.scripts.train", "--config=cosmos_policy/config/config.py",
                     *(["--dryrun"] if dryrun else []), "--", *overrides]


def execute(cmd, env, log_file):
    """Tee native output to the terminal and file, as the LIBERO/RoboCasa launchers do."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"Writing log to {log_file}")
    child_env = dict(env, PYTHONUNBUFFERED="1")
    with log_file.open("a", encoding="utf-8", buffering=1) as stream:
        with subprocess.Popen(cmd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1,
                              start_new_session=True) as process:
            try:
                for line in process.stdout:
                    stream.write(line)
                    sys.stdout.write(line)
                    sys.stdout.flush()
                return process.wait()
            except BaseException as exc:
                # A separate process group lets Ctrl-C stop only this launch and its workers.
                try:
                    os.killpg(process.pid, signal.SIGINT if isinstance(exc, KeyboardInterrupt) else signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                raise


def check_resume(saved, requested):
    # Extending the stop step must not stretch or restart the original LR schedule.
    if type(requested["max_steps"]) is not int or requested["max_steps"] < saved["max_steps"]:
        raise ValueError("Resume max_steps may only stay unchanged or increase")
    if requested.get("scheduler_decay_steps", requested["max_steps"]) != saved.get("scheduler_decay_steps", saved["max_steps"]):
        raise ValueError("Resume configuration changed: scheduler_decay_steps")
    for key in ("batch_size_per_gpu", "world_size"):
        if type(requested[key]) is not int or requested[key] < 1:
            raise ValueError(f"Invalid resume configuration: {key}")
    if saved["batch_size_per_gpu"] * saved["world_size"] != requested["batch_size_per_gpu"] * requested["world_size"]:
        raise ValueError("Resume effective batch changed: batch_size_per_gpu * world_size")
    if saved["updates_per_epoch"] != requested["updates_per_epoch"]:
        raise ValueError("Resume configuration changed: updates_per_epoch")
    for key in ("manifest_sha256", "data_dir",
                "learning_rate", "warmup_steps", "seed", "weight_decay",
                "adam_beta1", "adam_beta2", "adam_eps", "grad_clip", "lr_start_factor", "lr_end_factor"):
        if saved[key] != requested[key]:
            raise ValueError(f"Resume configuration changed: {key}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, default=os.environ.get("B601_TASK", "drawer"))
    p.add_argument("--data-dir", default=os.environ.get("B601_DATA_DIR"))
    p.add_argument("--data-root", default=str(Path(os.environ.get("BASE_DATASETS_DIR", ".")) / "B601-Cosmos-Policy/preprocessed"))
    p.add_argument("--output-root", default=os.environ.get("IMAGINAIRE_OUTPUT_ROOT", "."))
    p.add_argument("--job-name", default=None, help="Explicit override, e.g. to resume a legacy run; default comes only from config")
    p.add_argument("--batch-size", default=os.environ.get("TRAIN_BATCH_SIZE", "auto"))
    p.add_argument("--max-steps", type=int, default=int(os.environ.get("MAX_ITER", "14980")))
    p.add_argument("--nproc-per-node", type=int, default=int(os.environ.get("NPROC_PER_NODE", "4")))
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--scheduler-decay-steps", type=int, help="Step reaching the tail LR; defaults to max steps for a new run, saved schedule on resume")
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--checkpoint-steps", type=int)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--checkpoint-path", help="Initial pretrained weights; resume uses the run's saved checkpoint")
    p.add_argument("--checkpoint-keep", type=int, default=4)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--adam-beta1", type=float, default=.9)
    p.add_argument("--adam-beta2", type=float, default=.99)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.)
    p.add_argument("--lr-start-factor", type=float, default=.01)
    p.add_argument("--lr-end-factor", type=float, default=.1)
    p.add_argument("--dryrun", action="store_true", help="Compose native config and check data; no model updates")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False,
                   help="Resume a saved checkpoint; --no-resume overrides the shell RESUME setting")
    a = p.parse_args()
    # A config/data check never restores weights, regardless of the shell RESUME setting.
    if a.dryrun:
        a.resume = False
    if a.batch_size != "auto" and (not a.batch_size.isdigit() or int(a.batch_size) < 1):
        p.error("--batch-size must be auto or a positive integer")
    data = Path(a.data_dir or Path(a.data_root) / a.task).resolve()
    manifest = json.loads((data / "manifest.json").read_text())
    if {e["task"] for e in manifest["episodes"]} != {TASKS[a.task]}:
        raise ValueError("Selected task differs from prepared dataset labels")
    output = Path(a.output_root).resolve()
    name = a.job_name or finetune_job(a.task)["name"]
    if Path(name).name != name or name in (".", ".."):
        p.error("--job-name must be a directory name")
    run = run_directory(output, a.task, name)
    check_existing_run(run, a.resume, a.dryrun)
    log.info(f"Job: {name} | Task: {TASKS[a.task]}")
    log.info(f"Data: {data} | Output: {run}")
    saved = json.loads((run / "training_plan.json").read_text()) if a.resume else None
    batch = saved["batch_size_per_gpu"] if saved and a.batch_size == "auto" else (32 if a.batch_size == "auto" else int(a.batch_size))
    plan_options = dict(max_steps=a.max_steps, world_size=a.nproc_per_node, learning_rate=a.learning_rate,
                        warmup_steps=a.warmup_steps, checkpoint_steps=a.checkpoint_steps, num_workers=a.num_workers,
                        checkpoint_keep=a.checkpoint_keep, logging_steps=a.logging_steps, seed=a.seed,
                        weight_decay=a.weight_decay, adam_beta1=a.adam_beta1, adam_beta2=a.adam_beta2,
                        adam_eps=a.adam_eps, grad_clip=a.grad_clip, lr_start_factor=a.lr_start_factor,
                        lr_end_factor=a.lr_end_factor, checkpoint_path=a.checkpoint_path,
                        scheduler_decay_steps=a.scheduler_decay_steps)
    plan = step_plan(manifest, batch, **plan_options)
    env = dict(os.environ, B601_TASK=a.task, B601_DATA_DIR=str(data), IMAGINAIRE_OUTPUT_ROOT=str(output),
               B601_PROBE="0", B601_SMOKE="0", WANDB_MODE="disabled", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               OMP_THREAD_LIMIT="1", TORCHINDUCTOR_COMPILE_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("DETERMINISTIC", None)
    hardware = json.loads(subprocess.check_output([sys.executable, "-c",
        "import torch,json; n=torch.cuda.device_count(); print(json.dumps(dict(count=n,"
        "names=[torch.cuda.get_device_name(i) for i in range(n)],"
        "memory_bytes=[torch.cuda.get_device_properties(i).total_memory for i in range(n)],"
        "free_bytes=[torch.cuda.mem_get_info(i)[0] for i in range(n)])))"], env=env, text=True))
    if hardware["count"] != a.nproc_per_node:
        raise ValueError("Visible CUDA devices must match --nproc-per-node")
    if any(f < t*.9 for f, t in zip(hardware["free_bytes"], hardware["memory_bytes"])):
        raise RuntimeError("Visible GPUs are already in use; inspect GPU selection")
    preflight = [sys.executable, "-m", "cosmos_policy.experiments.robot.b601.preflight",
                 "--data-dir", str(data), "--world-size", str(a.nproc_per_node), "--batch-size", str(batch)]
    if execute(preflight, env, run / "checks/preflight.log"):
        raise RuntimeError("Data preflight failed")
    if not a.dryrun and not a.resume and a.batch_size == "auto":
        from .batch_size import probe_batch
        batch = probe_batch(manifest, env, output, name, hardware, plan_options)
        plan = step_plan(manifest, batch, **plan_options)
    plan.update(data_dir=str(data), manifest_sha256=digest(data / "manifest.json"), task=a.task,
                job_name=name, run_dir=str(run), hardware=hardware)
    if saved:
        saved_decay = saved.get("scheduler_decay_steps", saved["max_steps"])
        if a.scheduler_decay_steps is not None and a.scheduler_decay_steps != saved_decay:
            raise ValueError("Resume configuration changed: scheduler_decay_steps")
        plan["scheduler_decay_steps"] = saved_decay
        check_resume(saved, plan)
        log.info(f"Preserving original LR schedule: decay_steps={plan['scheduler_decay_steps']}, "
                 f"tail_lr={plan['learning_rate'] * plan['lr_end_factor']:g}")
    log.info(f"{'Checking' if a.dryrun else 'Resuming' if a.resume else 'Starting'} {name}: "
             f"max_iter={a.max_steps}, batch_size={batch}/GPU, world_size={a.nproc_per_node}, "
             f"lr={a.learning_rate:g}, logging_iter={a.logging_steps}")
    work_dir = run / "checks" if a.dryrun else run
    work_dir.mkdir(parents=True, exist_ok=True)
    write(work_dir / ("review_plan.json" if a.dryrun else "training_plan.json"), plan)
    cmd = command(plan, name, dryrun=a.dryrun, subdir="checks" if a.dryrun else None)
    write(work_dir / "launch.json", dict(command=cmd, dryrun=a.dryrun))
    if execute(cmd, env, work_dir / "console.log"):
        raise RuntimeError(f"Native training entry failed: {work_dir / 'console.log'}")
    if not a.dryrun:
        last = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])
        if last["iteration"] != a.max_steps:
            raise RuntimeError("Requested optimizer step count not reached")
    log.info(f"{'Config and data checks passed' if a.dryrun else 'Training complete'}: {work_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.warning("Training launcher interrupted.")
        sys.exit(130)
