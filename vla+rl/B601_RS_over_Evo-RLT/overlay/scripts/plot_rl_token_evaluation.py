#!/usr/bin/env python3
"""Plot fixed-sample RL Token reconstruction with episode-bootstrap intervals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-csv', default='docs/figures/cube2box_rl_token_evaluation_source.csv')
    parser.add_argument('--output-prefix', default='docs/figures/cube2box_rl_token_evaluation')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--resamples', type=int, default=2000)
    parser.add_argument('--yscale', choices=['linear', 'log'], default='linear')
    args = parser.parse_args()
    source, output = project_path(args.source_csv), project_path(args.output_prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if r['step']]
    steps = sorted({int(r['step']) for r in rows})
    episodes = sorted({int(r['episode_index']) for r in rows})
    if len(steps) < 2 or len(episodes) < 2:
        raise ValueError('At least two checkpoints and episodes are required')
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(episodes), (args.resamples, len(episodes)))
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 8, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'legend.frameon': False, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'savefig.facecolor': 'white',
    })
    width_mm = 92
    height_mm = 72
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    fig.subplots_adjust(left=.20, right=.975, bottom=.19, top=.84)
    series = [
        ('matched', 'Matched', '#0072B2', 'o', '-'),
        ('mismatched', 'Mismatched', '#D55E00', 's', '--'),
        ('zero', 'Zero', '#7F7F7F', '^', ':'),
    ]
    summary = []
    for condition, label, color, marker, linestyle in series:
        means, lower, upper = [], [], []
        for step in steps:
            lookup = {int(r['episode_index']): float(r['mse']) for r in rows
                      if int(r['step']) == step and r['condition'] == condition}
            if len(lookup) != len(episodes):
                raise ValueError(f'Incomplete episode set: {condition}, {step}')
            values = np.array([lookup[ep] for ep in episodes])
            if not np.isfinite(values).all():
                raise ValueError('Non-finite reconstruction MSE')
            if args.yscale == 'log' and np.any(values <= 0):
                raise ValueError('Log scale requires strictly positive MSE')
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            mean = values.mean()
            means.append(mean); lower.append(low); upper.append(high)
            summary.append({'step': step, 'condition': condition, 'mean_mse': mean,
                            'ci95_low': low, 'ci95_high': high})
        means = np.asarray(means)
        ax.errorbar(steps, means, yerr=[means - lower, upper - means],
                    label=label, color=color, marker=marker, linestyle=linestyle,
                    markersize=3.6, linewidth=1.2, elinewidth=.8, capsize=2,
                    markeredgewidth=.7, zorder=3)
    ax.set(xlabel='RL Token training step', ylabel='Reconstruction MSE',
           xticks=steps, yscale=args.yscale)
    ax.set_xlim(min(steps) - .07 * (max(steps) - min(steps)),
                max(steps) + .07 * (max(steps) - min(steps)))
    ax.margins(y=.15)
    ax.grid(axis='y', color='#E5E5E5', linewidth=.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.025), ncol=3,
              handlelength=1.6, handletextpad=.4, columnspacing=1.0,
              borderaxespad=0)
    fig.canvas.draw()
    audit = {'status': 'NOT APPLICABLE', 'reason': 'One plot area; no comparable multi-panel geometry.',
             'plot_areas': 1, 'width_mm': 92, 'height_mm': 72}
    output.with_suffix('.alignment.json').write_text(json.dumps(audit, indent=2) + '\n')
    for extension in ['.svg', '.pdf', '.png']:
        fig.savefig(output.with_suffix(extension), dpi=600)
    plt.close(fig)
    with output.with_suffix('.summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    provenance = {
        'source': str(source.relative_to(PROJECT)) if source.is_relative_to(PROJECT) else str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'unit': 'episode mean across five fixed frames', 'episodes': len(episodes),
        'steps': steps, 'bootstrap_resamples': args.resamples, 'bootstrap_seed': args.seed,
        'interval': '95% percentile bootstrap across episodes', 'yscale': args.yscale,
        'metric': 'Full-prefix teacher-forced MSE on PI05 inference-prefill features',
        'note': 'Training-source diagnostic; bootstrap does not describe training-seed uncertainty.',
        'runtime': {'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
    }
    output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
