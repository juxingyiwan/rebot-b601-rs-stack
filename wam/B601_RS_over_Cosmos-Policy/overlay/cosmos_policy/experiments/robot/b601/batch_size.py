"""Measure per-GPU batch capacity using disposable native training runs."""
import json
import math
import time

from cosmos_policy._src.imaginaire.utils import log
from .train import command, execute, run_directory, step_plan
from cosmos_policy.datasets.b601_common import write_json as write


def probe_batch(manifest, env, root, task, hardware, plan_options):
    # task is the parent run's name; the dataset task comes from the launcher environment.
    dataset_task = env.get("B601_TASK", "drawer")
    attempt = f"batch_probes/attempt_{time.time_ns()}"
    probe_root = run_directory(root, dataset_task, task, attempt)
    records = []
    pass_batch, fail_batch = 0, None
    candidate = 32
    while True:
        plan = step_plan(manifest, candidate, **plan_options)
        plan["task"] = dataset_task
        subdir = f"{attempt}/bs{candidate}"
        run = run_directory(root, dataset_task, task, subdir)
        log_file = run / "console.log"
        log.info(f"Measuring batch capacity for {task}: batch_size={candidate}/GPU")
        # Twelve updates include tokenizer compilation, steady-state optimization and a real checkpoint save.
        rc = execute(command(plan, task, True, subdir=subdir), dict(env, B601_SMOKE="1", B601_PROBE="0"), log_file)
        path = run / "metrics.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        peak = max((r.get("peak_gpu_memory_bytes", 0) for r in rows), default=0)
        text = log_file.read_text(errors="replace").lower()
        memory_failure = any(x in text for x in ("out of memory", "failed to cuda calloc", "cuda_error_out_of_memory"))
        if rc and not memory_failure:
            raise RuntimeError(f"Non-memory probe failure; inspect {log_file}")
        passed = rc == 0 and [r["iteration"] for r in rows] == list(range(1,13)) and all(math.isfinite(r["loss"]) for r in rows)
        if rc == 0 and not passed:
            raise RuntimeError(f"Incomplete/nonfinite probe: {log_file}")
        # Leave a small fixed reserve for variable branch counts and communication allocations.
        accepted = passed and 0 < peak <= min(hardware["memory_bytes"]) - 2 * 2**30
        records.append({"batch": candidate, "passed": passed, "accepted": accepted,
            "peak_allocated_bytes": peak, "returncode": rc, "log": str(log_file), "run": str(run)})
        write(probe_root / "results.json", records)
        if accepted:
            pass_batch = max(pass_batch, candidate)
        else:
            fail_batch = candidate if fail_batch is None else min(fail_batch, candidate)
        if fail_batch is None:
            candidate += 8
        elif fail_batch - pass_batch > 1:
            candidate = (pass_batch + fail_batch) // 2
        else:
            break
    if pass_batch == 0:
        raise RuntimeError("No viable batch; inspect capacity probes")
    return pass_batch

