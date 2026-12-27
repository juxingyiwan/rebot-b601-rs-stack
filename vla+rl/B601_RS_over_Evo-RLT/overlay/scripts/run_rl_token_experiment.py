#!/usr/bin/env python3
"""Run one independent single-GPU RL Token experiment and its fixed-sample evaluation."""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]


def resolve(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT / path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--evaluation-config')
    args = parser.parse_args()
    os.chdir(PROJECT)
    config_path = resolve(args.config)
    cfg = json.loads(config_path.read_text())
    output = resolve(cfg['output_dir'])
    if not output.is_relative_to(PROJECT):
        raise ValueError('Experiment outputs must be inside the project')
    if output.exists():
        raise FileExistsError(output)
    logs = output.with_name(output.name + '_logs')
    logs.mkdir(parents=True, exist_ok=True)
    if (logs / 'status.json').exists():
        raise FileExistsError(logs / 'status.json')
    env = os.environ.copy()
    for name in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT']:
        env.pop(name, None)
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), ACCELERATE_GRADIENT_ACCUMULATION_STEPS='1',
               HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8',
               MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    env['TOKENIZER_PATH'] = cfg['policy']['tokenizer_path']
    train_command = [sys.executable, '-u', '-c',
        'from evo_rlt.adapters.lerobot import register; register(); '
        'from lerobot.scripts.lerobot_train import main; main()',
        '--config_path=' + str(config_path)]
    metadata = {'node': os.uname().nodename, 'project': str(PROJECT), 'gpu': args.gpu,
        'world_size': 1, 'gradient_accumulation_steps': 1, 'effective_batch_size': cfg['batch_size'],
        'steps': cfg['steps'], 'config': str(config_path.relative_to(PROJECT)),
        'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'command': train_command, 'started_at': datetime.now(timezone(timedelta(hours=8))).isoformat()}
    (logs / 'launch.json').write_text(json.dumps(metadata, indent=2) + '\n')
    start = time.monotonic()

    def status(phase, **values):
        row = {**metadata, 'phase': phase, 'elapsed_s': round(time.monotonic() - start, 2), **values}
        temporary = logs / 'status.json.writing'
        temporary.write_text(json.dumps(row, indent=2) + '\n')
        temporary.replace(logs / 'status.json')
        print(json.dumps(row), flush=True)

    def execute(command, log_name, phase):
        with (logs / log_name).open('wb') as stream:
            child = subprocess.Popen(command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
            status(phase, child_pid=child.pid, log=str((logs / log_name).relative_to(PROJECT)))
            code = child.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)

    try:
        execute(train_command, 'train.log', 'training')
        checkpoint = output / 'checkpoints/last/pretrained_model'
        saved = json.loads((checkpoint / 'train_config.json').read_text())
        for key in ['batch_size', 'steps', 'seed']:
            if saved[key] != cfg[key]:
                raise ValueError(f'Saved training configuration mismatch: {key}')
        for section, keys in [('policy', ['rl_token_lr']), ('optimizer', ['lr']),
                              ('scheduler', ['peak_lr', 'decay_lr', 'num_warmup_steps', 'num_decay_steps'])]:
            for key in keys:
                if saved[section][key] != cfg[section][key]:
                    raise ValueError(f'Saved training configuration mismatch: {section}.{key}')
        if args.evaluation_config:
            evaluation = output.with_name(output.name + '_evaluation')
            command = [sys.executable, '-u', str(PROJECT / 'scripts/evaluate_rl_token.py'),
                       '--config', str(resolve(args.evaluation_config)), '--output-dir', str(evaluation)]
            execute(command, 'evaluation.log', 'evaluating')
        status('completed', training_exit_code=0, checkpoint=str(checkpoint.relative_to(PROJECT)))
    except BaseException as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
