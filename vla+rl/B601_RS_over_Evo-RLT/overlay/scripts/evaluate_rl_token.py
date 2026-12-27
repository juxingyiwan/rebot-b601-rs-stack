#!/usr/bin/env python3
"""Evaluate fixed real-data reconstruction, conditioning and latent-state quality."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from safetensors.torch import load_file
from evo_rlt.adapters.lerobot import register
from evo_rlt.core.rl_token import RLTokenModule
from evo_rlt.core.utils import postprocess_prefix_tokens

PROJECT = Path(__file__).resolve().parents[1]


def resolve(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def summarize(values, episodes, cfg):
    unique = np.unique(episodes)
    means = np.array([values[episodes == ep].mean() for ep in unique])
    rng = np.random.default_rng(cfg['seed'])
    draws = rng.integers(0, len(means), (cfg['bootstrap_resamples'], len(means)))
    interval = np.quantile(means[draws].mean(axis=1), [.025, .975])
    return {'mean': float(means.mean()), 'ci95': interval.tolist(), 'episode_means': means.tolist()}


def metrics(pred, target, valid, image_count):
    error = (pred.float() - target.float()).square().mean(dim=-1)
    return {
        'mse': error.mean(dim=1),
        'valid_mse': (error * valid).sum(dim=1) / valid.sum(dim=1),
        'image_mse': error[:, :image_count].mean(dim=1),
        'first_token_mse': error[:, 0],
        'cosine': F.cosine_similarity(pred.float(), target.float(), dim=-1).mean(dim=1),
    }


def inference_prefix(policy, batch):
    """Use the exact prefix-only prefill used by PI05.sample_actions."""
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    pi05 = policy._pi05
    images, image_masks = pi05._preprocess_images(batch)
    embeddings, padding, attention = pi05.model.embed_prefix(
        images, image_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK])
    mask = pi05.model._prepare_attention_masks_4d(make_att_2d_masks(padding, attention))
    position = torch.cumsum(padding, dim=1) - 1
    backbone = pi05.model.paligemma_with_expert
    backbone.paligemma.model.language_model.config._attn_implementation = 'eager'
    outputs, _ = backbone.forward(attention_mask=mask, position_ids=position,
        past_key_values=None, inputs_embeds=[embeddings, None], use_cache=True)
    return outputs[0], padding


def latent_diagnostics(z, episodes, state, cfg):
    z = np.asarray(z, dtype=np.float64)
    centered = z - z.mean(axis=0)
    std = centered.std(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular ** 2
    probabilities = power / max(power.sum(), 1e-20)
    effective_rank = np.exp(-(probabilities * np.log(np.maximum(probabilities, 1e-20))).sum()) if power.sum() > 0 else 0
    unit = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    cosine = unit @ unit.T
    prediction = np.empty_like(state, dtype=np.float64)
    baseline = np.empty_like(state, dtype=np.float64)
    for fold in range(cfg['probe_folds']):
        test = episodes % cfg['probe_folds'] == fold
        train = ~test
        mean = z[train].mean(axis=0)
        scale = np.maximum(z[train].std(axis=0), 1e-6)
        x = (z[train] - mean) / scale
        xt = (z[test] - mean) / scale
        y_mean = state[train].mean(axis=0)
        gram = x @ x.T / z.shape[1]
        weights = np.linalg.solve(gram + cfg['probe_ridge_alpha'] * np.eye(len(x)), state[train] - y_mean)
        prediction[test] = (xt @ x.T / z.shape[1]) @ weights + y_mean
        baseline[test] = y_mean
    sse = ((prediction - state) ** 2).sum()
    baseline_sse = ((baseline - state) ** 2).sum()
    return {
        'feature_std_median': float(np.median(std)),
        'feature_std_min': float(std.min()),
        'feature_std_max': float(std.max()),
        'centered_variance_fraction': float((centered ** 2).sum() / max((z ** 2).sum(), 1e-20)),
        'effective_rank': float(effective_rank),
        'mean_pairwise_cosine': float(cosine[~np.eye(len(z), dtype=bool)].mean()),
        'normalized_state_probe_mse': float(sse / state.size),
        'normalized_state_mean_baseline_mse': float(baseline_sse / state.size),
        'normalized_state_probe_r2': float(1 - sse / max(baseline_sse, 1e-20)),
        'probe_note': 'Episode-disjoint linear-readout folds only; encoder itself saw the training-source dataset.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/evaluation/cube2box_rl_token.json')
    parser.add_argument('--output-dir')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    os.chdir(PROJECT)
    cfg = json.loads(resolve(args.config).read_text())
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    output = resolve(args.output_dir) if args.output_dir else resolve(cfg['output_dir']) / stamp
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'report.json').exists():
        raise FileExistsError(output / 'report.json')
    start = time.monotonic()

    def status(phase, **values):
        row = {'phase': phase, 'elapsed_s': round(time.monotonic() - start, 2), **values}
        write_json(output / 'status.json', row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    try:
        torch.set_num_threads(8)
        if args.device.startswith('cuda') and cfg.get('gpu_memory_fraction'):
            torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_fraction'])
        torch.manual_seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        register()
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        from lerobot.policies.factory import make_pre_post_processors
        from evo_rlt.adapters.lerobot.policies.modeling_rlt_token import RLTokenPolicy
        root = resolve(cfg['checkpoint_root'])
        final = root / f"{max(cfg['steps']):06d}" / 'pretrained_model'
        status('loading_model', checkpoint=str(final))
        policy = RLTokenPolicy.from_pretrained(str(final)).to(args.device).eval()
        pcfg = policy.config
        assert pcfg.norm_gamma == 0 and pcfg.token_pool_size == 0 and not pcfg.image_only
        assert pcfg.active_camera_indices is None
        preprocessor, _ = make_pre_post_processors(
            policy_cfg=pcfg, pretrained_path=final,
            preprocessor_overrides={'device_processor': {'device': args.device}})
        meta = LeRobotDatasetMetadata(cfg['dataset_repo_id'], root=resolve(cfg['dataset_root']))
        dataset = LeRobotDataset(cfg['dataset_repo_id'], root=resolve(cfg['dataset_root']),
            delta_timestamps={'action': [i / meta.fps for i in range(pcfg.chunk_size)]},
            tolerance_s=.04, video_backend='pyav')
        all_episodes = np.asarray(dataset.hf_dataset['episode_index'], dtype=np.int64)
        selected = []
        for ep in np.unique(all_episodes):
            indices = np.flatnonzero(all_episodes == ep)
            offsets = np.rint(np.linspace(.05, .95, cfg['frames_per_episode']) * (len(indices) - 1)).astype(int)
            selected.extend(indices[np.unique(offsets)].tolist())
        selected = np.asarray(selected, dtype=int)
        episodes = all_episodes[selected]
        samples = [{'dataset_index': int(i), 'episode_index': int(ep)} for i, ep in zip(selected, episodes)]
        write_json(output / 'samples.json', samples)
        loader = DataLoader(Subset(dataset, selected.tolist()), batch_size=cfg['batch_size'], shuffle=False,
            num_workers=cfg['num_workers'])
        tokens, masks, states = [], [], []
        image_count = policy._num_image_tokens
        prefix_checks = None
        with torch.inference_mode():
            for b, raw in enumerate(loader):
                batch = preprocessor(raw)
                hidden, valid = inference_prefix(policy, batch)
                if b == 0:
                    repeated, _ = inference_prefix(policy, batch)
                    repeat_error = (repeated.float() - hidden.float()).abs().max().item()
                    assert repeat_error < 1e-3, repeat_error
                    _, _, train_a = policy._forward_pi05_with_prefix(batch, reduction='mean')
                    _, _, train_b = policy._forward_pi05_with_prefix(batch, reduction='mean')
                    stochastic_delta = (train_a.float() - train_b.float()).abs()
                    route_delta = (train_a.float() - hidden.float()).square().mean(dim=-1)
                    prefix_checks = {
                        'inference_repeat_max_abs': repeat_error,
                        'training_repeat_max_abs_all': stochastic_delta.max().item(),
                        'training_repeat_max_abs_valid': stochastic_delta[valid].max().item(),
                        'training_repeat_max_abs_padding': stochastic_delta[~valid].max().item() if (~valid).any() else 0,
                        'training_vs_inference_mse_all': route_delta.mean().item(),
                        'training_vs_inference_mse_valid': route_delta[valid].mean().item(),
                        'training_vs_inference_mse_padding': route_delta[~valid].mean().item() if (~valid).any() else 0,
                        'valid_token_count_per_sample': valid.sum(dim=1).tolist(),
                    }
                    status('prefix_checks', **prefix_checks)
                prefix = postprocess_prefix_tokens(hidden.float(), image_only=False,
                    num_image_tokens=image_count, pool_size=0)
                assert valid.shape == prefix.shape[:2]
                tokens.append(prefix.cpu());masks.append(valid.cpu())
                states.append(batch['observation.state'].reshape(len(prefix), -1)[:, :pcfg.proprio_dim].cpu())
                status('extracting_features', batches=b + 1, samples=sum(len(t) for t in tokens), total=len(selected))
        tokens = torch.cat(tokens);valid = torch.cat(masks);state = torch.cat(states).numpy()
        pooled = (tokens * valid[:, :, None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        architecture = dict(token_dim=pcfg.rl_token_dim, nhead=pcfg.rl_token_nhead,
            num_enc_layers=pcfg.rl_token_enc_layers, num_dec_layers=pcfg.rl_token_dec_layers,
            ff_dim=pcfg.rl_token_ff_dim, num_rl_tokens=pcfg.rl_token_num_rl_tokens)
        rng = np.random.default_rng(cfg['seed'])
        for _ in range(10000):
            mismatch = rng.permutation(len(selected))
            if np.all(episodes != episodes[mismatch]):break
        else:raise RuntimeError('Could not form cross-episode mismatches')
        write_json(output / 'mismatched_sample_indices.json', mismatch.tolist())
        report = {'config': cfg, 'dataset_frames': len(dataset), 'evaluation_samples': len(selected),
            'evaluation_episodes': len(np.unique(episodes)), 'split_note': 'Fixed stratified diagnostic samples from training-source data; no independent encoder holdout.',
            'seed_count': 1, 'teacher_forcing': True, 'prefix_shape_per_sample': list(tokens.shape[1:]),
            'image_tokens': image_count, 'compression_ratio': tokens.shape[1] / pcfg.rl_token_num_rl_tokens,
            'prefix_source': 'PI05 sample_actions prefix-only inference prefill',
            'prefix_checks': prefix_checks, 'checkpoints': {},
            'mean_pool_state_probe': latent_diagnostics(pooled.numpy(), episodes, state, cfg)}
        rows, latent_archive = [], {'episode_index': episodes, 'dataset_index': selected, 'normalized_state': state}
        for label, step in [('random_init', None)] + [(str(step), step) for step in cfg['steps']]:
            status('evaluating_checkpoint', checkpoint=label)
            if step is None:
                torch.manual_seed(cfg['seed'])
                module = RLTokenModule(**architecture).to(args.device).eval()
                provenance = {'random_seed': cfg['seed'], 'note': 'Random initialized control, not a saved step-zero checkpoint.'}
            else:
                module = policy.rl_token
                filename = root / f'{step:06d}' / 'pretrained_model/model.safetensors'
                weights = load_file(str(filename))
                assert all(k.startswith('rl_token.') for k in weights)
                module.load_state_dict({k.removeprefix('rl_token.'):v for k,v in weights.items()}, strict=True)
                del weights
                module.eval()
                provenance = {'path': str(filename), 'sha256': digest(filename)}
            latent = []
            with torch.inference_mode():
                for i in range(0, len(tokens), cfg['batch_size']):
                    latent.append(module.encode_multi(tokens[i:i + cfg['batch_size']].to(args.device)).cpu())
                latent = torch.cat(latent)
                collected = {condition:{} for condition in ['matched','mismatched','zero']}
                for i in range(0, len(tokens), cfg['batch_size']):
                    j = min(i + cfg['batch_size'], len(tokens))
                    target = tokens[i:j].to(args.device);mask = valid[i:j].to(args.device)
                    memory = {'matched': latent[i:j], 'mismatched': latent[mismatch[i:j]], 'zero': torch.zeros_like(latent[i:j])}
                    for condition,z in memory.items():
                        prediction = module.decode(z.to(args.device), target)
                        assert torch.isfinite(prediction).all()
                        for metric,value in metrics(prediction, target, mask, image_count).items():
                            collected[condition].setdefault(metric,[]).append(value.cpu().numpy())
            entry = {'provenance':provenance, 'conditions':{}, 'latent':latent_diagnostics(latent.mean(dim=1).numpy(),episodes,state,cfg)}
            for condition,values in collected.items():
                values = {k:np.concatenate(v) for k,v in values.items()}
                collected[condition] = values
                entry['conditions'][condition] = {k:summarize(v,episodes,cfg) for k,v in values.items()}
                for ep in np.unique(episodes):
                    rows.append({'checkpoint':label,'step':step if step is not None else '', 'condition':condition,
                        'episode_index':int(ep),**{k:float(v[episodes==ep].mean()) for k,v in values.items()}})
            difference = collected['mismatched']['mse'] - collected['matched']['mse']
            entry['mismatched_minus_matched_mse'] = summarize(difference,episodes,cfg)
            entry['mismatch_relative_increase_pct'] = 100 * float(difference.mean()) / float(collected['matched']['mse'].mean())
            report['checkpoints'][label] = entry
            latent_archive['latent_'+label] = latent.mean(dim=1).numpy()
            write_json(output / 'report.json', report)
            if step is None:del module
        zero = tokens.square().mean(dim=(1,2)).numpy()
        previous = (tokens[:,1:] - tokens[:,:-1]).square().mean(dim=(1,2)).numpy()
        report['baselines'] = {'zero_embedding_mse':summarize(zero,episodes,cfg),
            'previous_token_copy_mse_excluding_first':summarize(previous,episodes,cfg)}
        report['elapsed_s'] = time.monotonic() - start
        report['peak_gpu_allocated_gib'] = torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_available() else None
        write_json(output / 'report.json',report)
        with (output / 'episode_metrics.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(output / 'latents_and_state.npz',**latent_archive)
        status('completed',report=str(output/'report.json'),elapsed_s=round(report['elapsed_s'],2))
    except BaseException as error:
        status('failed',error=repr(error));traceback.print_exc();raise


if __name__ == '__main__':
    main()
