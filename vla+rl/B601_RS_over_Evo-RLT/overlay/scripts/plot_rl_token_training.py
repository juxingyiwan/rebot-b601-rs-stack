#!/usr/bin/env python3
"""Compare RL Token training loss at matched data exposure."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
METRIC = re.compile(r'INFO (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d).*? step:\S+ smpl:\S+.*? loss:([\d.eE+-]+).*? lr:([\d.eE+-]+) updt_s:([\d.eE+-]+)')


def resolve(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def extract(cfg, source, prefix):
    rows, provenance = [], []
    for run in cfg['runs']:
        log, config = resolve(run['log']), resolve(run['train_config'])
        training = json.loads(config.read_text())
        if training['resume']:
            raise ValueError('Exact step recovery requires a fresh, uninterrupted run')
        interval, steps = training['log_freq'], training['steps']
        text = log.read_text(encoding='utf-8')
        matches = [METRIC.search(line) for line in text.splitlines()]
        matches = [m for m in matches if m]
        complete = 'End of training' in text
        if len(matches) > steps // interval or (complete and len(matches) != steps // interval):
            raise ValueError(f'Missing or duplicated log windows: {run["id"]}')
        effective_batch = training['batch_size'] * run['world_size']
        for ordinal, match in enumerate(matches, 1):
            step = ordinal * interval
            rows.append({'run_id': run['id'], 'step': step,
                'epoch': step * effective_batch / cfg['dataset_frames'],
                'samples': step * effective_batch, 'loss': float(match[2]),
                'learning_rate': float(match[3]), 'update_s': float(match[4]),
                'window_updates': interval, 'timestamp': match[1] + '+08:00',
                'source_log': run['log']})
        provenance.append({'run_id': run['id'], 'source_log': run['log'],
            'log_sha256': hashlib.sha256(log.read_bytes()).hexdigest(),
            'train_config': run['train_config'], 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
            'effective_batch': effective_batch, 'world_size': run['world_size'],
            'seed': training['seed'], 'total_steps': steps, 'training_complete': complete,
            'logged_windows': len(matches), 'log_interval': interval,
            'last_logged_step': len(matches) * interval, 'unlogged_final_updates': steps % interval if complete else None})
    source.parent.mkdir(parents=True, exist_ok=True)
    with source.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(prefix.with_suffix('.data.json'), {
        'runs': provenance, 'records': len(rows),
        'step_recovery': 'Ordinal log window multiplied by log_freq; printed K-format steps are rounded.',
        'unlogged_updates': 'Final partial windows have no recorded mean and are not fabricated.',
        'averaging': 'Non-overlapping 20-update means reported by LeRobot; no additional smoothing.',
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/evaluation/cube2box_rl_token_loss.json')
    parser.add_argument('--extract', action='store_true', help='Refresh portable source CSV from cluster logs')
    args = parser.parse_args()
    cfg = json.loads(resolve(args.config).read_text())
    source, prefix = resolve(cfg['source_csv']), resolve(cfg['output_prefix'])
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.extract:
        extract(cfg, source, prefix)
    with source.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'legend.frameon': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .7, 'xtick.major.width': .7,
        'ytick.major.width': .7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'savefig.facecolor': 'white'})
    width_mm = 92
    height_mm = 72
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.subplots_adjust(left=.17, right=.97, bottom=.19, top=.97)
    summaries = []
    for run in cfg['runs']:
        subset = [r for r in rows if r['run_id'] == run['id']]
        x = np.array([float(r['epoch']) for r in subset])
        y = np.array([float(r['loss']) for r in subset])
        if not len(x) or not np.isfinite(y).all() or np.any(y <= 0) or np.any(np.diff(x) <= 0):
            raise ValueError('Log-scale loss must be positive and exposure strictly increasing')
        ax.plot(x, y, color=run['color'], linestyle=run['linestyle'], linewidth=1.1,
                label=run['label'])
        ax.plot(x[-1], y[-1], color=run['color'], marker=run['marker'], markersize=3.5)
        summaries.append({'run_id': run['id'], 'last_logged_epoch': float(x[-1]),
                          'last_logged_mean_loss': float(y[-1]), 'logged_windows': len(x)})
    ax.set(xlabel='Training data exposure (epochs)', ylabel='Training reconstruction MSE', yscale='log')
    ax.set_xlim(0, max(float(r['epoch']) for r in rows) * 1.035)
    ax.set_xticks([0, .25, .5, .75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 3, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', handlelength=2.0, labelspacing=.5, borderaxespad=.7)
    fig.canvas.draw()
    write_json(prefix.with_suffix('.alignment.json'), {'status': 'NOT APPLICABLE', 'plot_areas': 1,
        'reason': 'One shared plot area, no comparable multi-panel geometry.'})
    for extension in ['.svg', '.pdf', '.png']:
        fig.savefig(prefix.with_suffix(extension), dpi=600)
    plt.close(fig)
    write_json(prefix.with_suffix('.provenance.json'), {
        'source_csv': cfg['source_csv'], 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'x': 'Optimizer updates times effective batch divided by 17044 frames',
        'y': 'Non-overlapping 20-update mean training MSE; logarithmic axis',
        'smoothing': 'None beyond the training logger averages',
        'uncertainty': 'One training seed per setting; no replicate uncertainty band available.',
        'scope': 'Training loss; separate fixed-sample reconstruction reports assess saved models.',
        'runtime': {'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
        'width_mm': width_mm, 'height_mm': height_mm, 'runs': summaries})
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
