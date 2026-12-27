from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any


DEFAULT_WORKSPACE = Path("runs/cube2box")
DEFAULT_ACTIVE_LINK = DEFAULT_WORKSPACE / "active"
DEFAULT_BASE_POLICY = "~/.cache/evo-rlt/models/cube2box_ac_rlt60000_step050000"
DEFAULT_OFFLINE_CACHE = "runs/cube2box/transition_cache_rlt60000_c10_s2"

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,79}$")
ROUND_DIR_RE = re.compile(r"^r(\d+)_(.+)$")


def validate_slug(name: str) -> str:
    """Validate an experiment slug for directory and CLI safety."""
    if not SLUG_RE.fullmatch(name):
        raise ValueError(
            f"实验名称不合法: {name!r}（仅允许小写字母/数字/._-，长度 2..80，例如 rlt60k_hil_b030_m50）"
        )
    return name


def format_mtime_timestamp(path: Path) -> str:
    """Format a file or directory mtime in local YYYYMMDD_HHMMSS form."""
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")


def unique_name(parent: Path, base_name: str, *, also_check_log: bool = False) -> str:
    """Return base_name or base_name_NN so paths do not collide."""
    candidate = base_name
    suffix = 1
    while (parent / candidate).exists() or (also_check_log and (parent / f"{candidate}.log").exists()):
        candidate = f"{base_name}_{suffix:02d}"
        suffix += 1
    return candidate


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_completed_dataset(dataset_dir: Path) -> tuple[bool, int]:
    """Return (True, total_episodes) when dataset_dir holds >=1 recorded episode."""
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        return False, 0
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        episodes = int(info.get("total_episodes", 0) or 0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False, 0
    return episodes > 0, episodes


def resolve_exp_dir(
    exp_dir: Path | None = None,
    *,
    workspace: Path = DEFAULT_WORKSPACE,
) -> Path:
    """Resolve an experiment directory path or active symlink to its concrete directory."""
    candidate = exp_dir if exp_dir is not None else (workspace / "active")
    candidate = candidate.expanduser()
    if candidate.is_symlink() and not candidate.exists():
        raise FileNotFoundError(f"当前 active 符号链接指向不存在的目录: {candidate}")
    if not candidate.exists():
        raise FileNotFoundError(
            f"实验目录不存在: {candidate}（请先运行 exp_cycle.py init <name> 或 exp_cycle.py use <name>）"
        )
    if not candidate.is_dir():
        raise NotADirectoryError(f"实验路径不是目录: {candidate}")
    return candidate.resolve()


def set_active_experiment(workspace: Path, name: str) -> Path:
    """Point workspace/active symlink to experiments/<name> atomically."""
    validate_slug(name)
    workspace = workspace.expanduser()
    exp_dir = workspace / "experiments" / name
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"实验目录不存在，无法切换 active: {exp_dir}")

    active_link = workspace / "active"
    if active_link.exists() and not active_link.is_symlink():
        raise IsADirectoryError(f"{active_link} 是普通目录而非软链接，拒绝覆盖以防数据丢失")

    workspace.mkdir(parents=True, exist_ok=True)
    target = Path("experiments") / name
    tmp_link = workspace / f".active.tmp_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(target)
    tmp_link.replace(active_link)
    return active_link


def list_round_dirs(exp_dir: Path) -> list[Path]:
    """Return all rXX_<ts> directories inside exp_dir/rounds ordered by round index then name."""
    rounds_root = exp_dir / "rounds"
    if not rounds_root.is_dir():
        return []
    matched: list[tuple[int, str, Path]] = []
    for entry in rounds_root.iterdir():
        if not entry.is_dir():
            continue
        m = ROUND_DIR_RE.fullmatch(entry.name)
        if m is None:
            continue
        matched.append((int(m.group(1)), entry.name, entry))
    matched.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in matched]


def _next_round_index(exp_dir: Path) -> int:
    rounds = list_round_dirs(exp_dir)
    if not rounds:
        return 1
    max_idx = 0
    for r in rounds:
        m = ROUND_DIR_RE.fullmatch(r.name)
        if m is not None:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def rotate_dataset_slot(exp_dir: Path, slot_name: str = "dataset_current") -> dict[str, Any]:
    """Archive a completed dataset_current to rounds/r<NN>_<ts>/dataset or remove 0-ep shells."""
    exp_dir = resolve_exp_dir(exp_dir)
    dataset_dir = exp_dir / slot_name
    log_path = dataset_dir.with_suffix(".log")
    if not dataset_dir.exists():
        if log_path.exists():
            log_path.unlink()
            return {"action": "cleaned_empty", "path": str(log_path)}
        return {"action": "none"}

    valid, episodes = is_valid_completed_dataset(dataset_dir)
    if not valid:
        shutil.rmtree(dataset_dir)
        if log_path.exists():
            log_path.unlink()
        return {"action": "cleaned_empty", "path": str(dataset_dir)}

    info_path = dataset_dir / "meta" / "info.json"
    ts = format_mtime_timestamp(info_path)
    rounds_root = exp_dir / "rounds"
    rounds_root.mkdir(parents=True, exist_ok=True)
    round_idx = _next_round_index(exp_dir)
    round_name = unique_name(rounds_root, f"r{round_idx:02d}_{ts}")
    round_dir = rounds_root / round_name
    round_dir.mkdir(parents=True, exist_ok=True)

    dest_ds = round_dir / "dataset"
    shutil.move(str(dataset_dir), str(dest_ds))
    if log_path.exists():
        shutil.move(str(log_path), str(round_dir / "dataset.log"))

    return {
        "action": "archived",
        "round": round_name,
        "timestamp": ts,
        "episodes": episodes,
        "round_dir": str(round_dir),
        "dest": str(dest_ds),
    }


def _find_highest_checkpoint(train_dir: Path) -> tuple[int, Path] | None:
    ckpt_root = train_dir / "checkpoints"
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, int, Path]] = []
    for entry in ckpt_root.iterdir():
        if not entry.is_dir():
            continue
        model_dir = entry / "pretrained_model"
        if not ((model_dir / "model.safetensors").is_file() and (model_dir / "config.json").is_file()):
            continue
        if entry.name.isdigit():
            candidates.append((1, int(entry.name), model_dir))
        else:
            candidates.append((0, int((model_dir / "model.safetensors").stat().st_mtime), model_dir))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, step_or_ts, best_dir = candidates[-1]
    step = int(best_dir.parent.name) if best_dir.parent.name.isdigit() else step_or_ts
    return step, best_dir


def _pick_target_round_for_train(exp_dir: Path) -> Path | None:
    """Pick the round directory that produced train_current."""
    rounds = list_round_dirs(exp_dir)
    if not rounds:
        return None
    mixed_rounds = [r for r in rounds if (r / "mix_manifest.json").is_file()]
    if mixed_rounds:
        untrained = [r for r in mixed_rounds if not (r / "train").exists()]
        return untrained[-1] if untrained else mixed_rounds[-1]
    untrained_any = [r for r in rounds if not (r / "train").exists()]
    return untrained_any[-1] if untrained_any else rounds[-1]


def rotate_train_slot(exp_dir: Path, *, prefer_as_primary: bool = False) -> dict[str, Any]:
    """Archive completed train_current into its round folder or clean 0-ckpt shells."""
    exp_dir = resolve_exp_dir(exp_dir)
    train_dir = exp_dir / "train_current"
    train_log = exp_dir / "train_current.log"
    if not train_dir.exists():
        if train_log.exists():
            train_log.unlink()
            return {"action": "cleaned_empty", "path": str(train_log)}
        return {"action": "none"}

    best = _find_highest_checkpoint(train_dir)
    if best is None:
        shutil.rmtree(train_dir)
        if train_log.exists():
            train_log.unlink()
        return {"action": "cleaned_empty", "path": str(train_dir)}

    _, ckpt_model_dir = best
    new_ts = format_mtime_timestamp(ckpt_model_dir / "model.safetensors")
    target_round = _pick_target_round_for_train(exp_dir)

    if target_round is None:
        fallback_root = exp_dir / "unassigned_trains"
        fallback_root.mkdir(parents=True, exist_ok=True)
        tag = unique_name(fallback_root, new_ts, also_check_log=True)
        dest_dir = fallback_root / tag
        shutil.move(str(train_dir), str(dest_dir))
        if train_log.exists():
            shutil.move(str(train_log), str(fallback_root / f"{tag}.log"))
        return {
            "action": "archived",
            "round": None,
            "round_dir": None,
            "timestamp": tag,
            "dest": str(dest_dir),
        }

    existing_train = target_round / "train"
    existing_log = target_round / "train.log"
    if not existing_train.exists():
        shutil.move(str(train_dir), str(existing_train))
        if train_log.exists():
            shutil.move(str(train_log), str(existing_log))
        return {
            "action": "archived",
            "round": target_round.name,
            "round_dir": str(target_round),
            "timestamp": new_ts,
            "dest": str(existing_train),
        }

    if prefer_as_primary:
        old_best = _find_highest_checkpoint(existing_train)
        old_ts = (
            format_mtime_timestamp(old_best[1] / "model.safetensors")
            if old_best is not None
            else format_mtime_timestamp(existing_train)
        )
        prev_name = unique_name(target_round, f"train_prev_{old_ts}", also_check_log=True)
        shutil.move(str(existing_train), str(target_round / prev_name))
        if existing_log.exists():
            shutil.move(str(existing_log), str(target_round / f"{prev_name}.log"))
        shutil.move(str(train_dir), str(existing_train))
        if train_log.exists():
            shutil.move(str(train_log), str(existing_log))
        return {
            "action": "archived",
            "round": target_round.name,
            "round_dir": str(target_round),
            "timestamp": new_ts,
            "previous_archived": prev_name,
            "dest": str(existing_train),
        }

    prev_name = unique_name(target_round, f"train_prev_{new_ts}", also_check_log=True)
    dest_dir = target_round / prev_name
    shutil.move(str(train_dir), str(dest_dir))
    if train_log.exists():
        shutil.move(str(train_log), str(target_round / f"{prev_name}.log"))
    return {
        "action": "archived",
        "round": target_round.name,
        "round_dir": str(target_round),
        "timestamp": new_ts,
        "dest": str(dest_dir),
    }


def _replace_dir_contents(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / f".{dst.name}.tmp_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(src, tmp_dir, symlinks=False)
    backup_dir: Path | None = None
    if dst.exists():
        backup_dir = dst.parent / f".{dst.name}.old_{datetime.now():%Y%m%d_%H%M%S_%f}"
        dst.rename(backup_dir)
    tmp_dir.rename(dst)
    if backup_dir is not None and backup_dir.exists():
        shutil.rmtree(backup_dir)


def _write_provenance(
    policy_dir: Path,
    *,
    exp_name: str,
    round_id: str | None,
    source_checkpoint: str,
    step: int | None,
) -> dict[str, Any]:
    prov = {
        "experiment": exp_name,
        "round": round_id,
        "source_checkpoint": source_checkpoint,
        "step": step,
        "promoted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_sha256": sha256_file(policy_dir / "model.safetensors"),
    }
    (policy_dir / "deployment_provenance.json").write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return prov


def _select_fork_rounds(src_exp_dir: Path, up_to_round: str | None) -> list[Path]:
    src_rounds = list_round_dirs(src_exp_dir)
    if not src_rounds:
        raise RuntimeError(f"源实验 {src_exp_dir.name!r} 下没有任何已归档轮次")
    if not up_to_round:
        return src_rounds

    target = up_to_round.strip()
    exact_idx = [i for i, r in enumerate(src_rounds) if r.name == target]
    if exact_idx:
        return src_rounds[: exact_idx[0] + 1]

    m = re.fullmatch(r"r0*(\d+)", target)
    if m is not None:
        want_num = int(m.group(1))
        for i, r in enumerate(src_rounds):
            rm = ROUND_DIR_RE.fullmatch(r.name)
            if rm is not None and int(rm.group(1)) == want_num:
                return src_rounds[: i + 1]

    raise ValueError(f"源实验 {src_exp_dir.name!r} 中找不到指定轮次: {up_to_round!r}")


def init_experiment(
    name: str,
    *,
    workspace: Path = DEFAULT_WORKSPACE,
    base_policy: Path = Path(DEFAULT_BASE_POLICY),
    note: str = "",
    fork_rounds_from: str | None = None,
    up_to_round: str | None = None,
    activate: bool = True,
    reset_policy: bool = False,
) -> dict[str, Any]:
    """Create or initialize experiments/<name>, optionally fork rounds, and seed policy_current."""
    validate_slug(name)
    if up_to_round is not None and not fork_rounds_from:
        raise ValueError("--up-to-round 必须配合 --fork-rounds-from 使用")
    if fork_rounds_from == name:
        raise ValueError("不能从自身 fork 轮次数据")

    workspace = workspace.expanduser()
    exp_dir = workspace / "experiments" / name
    base_resolved = base_policy.expanduser().resolve()
    if not ((base_resolved / "model.safetensors").is_file() and (base_resolved / "config.json").is_file()):
        raise FileNotFoundError(f"Base policy 缺少 model.safetensors 或 config.json: {base_resolved}")

    forked_rounds: list[str] = []
    if fork_rounds_from:
        validate_slug(fork_rounds_from)
        src_exp_dir = workspace / "experiments" / fork_rounds_from
        if not src_exp_dir.is_dir():
            raise FileNotFoundError(f"源实验目录不存在: {src_exp_dir}")
        selected = _select_fork_rounds(src_exp_dir, up_to_round)
        if list_round_dirs(exp_dir):
            raise FileExistsError(f"目标实验 {name!r} 已包含 rounds 数据，拒绝覆盖 fork")
        (exp_dir / "rounds").mkdir(parents=True, exist_ok=True)
        for src_round in selected:
            src_ds = src_round / "dataset"
            valid, _ = is_valid_completed_dataset(src_ds)
            if not valid:
                raise RuntimeError(f"源轮次数据集无效（0 集或缺少 meta/info.json）: {src_ds}")
            dst_round = exp_dir / "rounds" / src_round.name
            dst_round.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_ds, dst_round / "dataset", symlinks=False)
            src_log = src_round / "dataset.log"
            if src_log.is_file():
                shutil.copy2(src_log, dst_round / "dataset.log")
            forked_rounds.append(src_round.name)
    else:
        (exp_dir / "rounds").mkdir(parents=True, exist_ok=True)

    meta_path = exp_dir / "experiment.json"
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta = {
        "name": name,
        "created_at": existing_meta.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_policy": str(base_resolved),
        "note": note if note else existing_meta.get("note", ""),
        "forked_from": fork_rounds_from or existing_meta.get("forked_from"),
        "forked_rounds": forked_rounds or existing_meta.get("forked_rounds", []),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    policy_current = exp_dir / "policy_current"
    if (policy_current / "model.safetensors").is_file() and not reset_policy:
        policy_action = "kept_existing"
        prov_path = policy_current / "deployment_provenance.json"
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else None
    else:
        _replace_dir_contents(base_resolved, policy_current)
        prov = _write_provenance(
            policy_current,
            exp_name=name,
            round_id=None,
            source_checkpoint=str(base_resolved),
            step=None,
        )
        policy_action = "initialized"

    active_link: Path | None = None
    if activate:
        active_link = set_active_experiment(workspace, name)

    return {
        "action": policy_action,
        "name": name,
        "exp_dir": str(exp_dir),
        "policy_current": str(policy_current),
        "forked_rounds": forked_rounds,
        "activated": activate,
        "active_link": str(active_link) if active_link is not None else None,
        "provenance": prov,
    }


def list_round_online_replay_dirs(exp_dir: Path) -> list[tuple[str, Path, int, Path]]:
    """Return (round_name, online_replay_dir, episodes, round_dir) for every valid round."""
    found: list[tuple[str, Path, int, Path]] = []
    for round_dir in list_round_dirs(exp_dir):
        valid, n_ep = is_valid_completed_dataset(round_dir / "dataset")
        replay_dir = round_dir / "dataset" / "online_replay"
        if valid and (replay_dir / "chunk_transitions_train.pt").is_file():
            found.append((round_dir.name, replay_dir, n_ep, round_dir))
    return found


def prepare_train(
    exp_dir: Path,
    *,
    offline_cache: Path = Path(DEFAULT_OFFLINE_CACHE),
    offline_prob: float = 0.5,
    proprio_dim: int = 7,
) -> dict[str, Any]:
    """Rotate train/dataset slots, rebuild mix_current, and snapshot mix_manifest into latest round."""
    exp_dir = resolve_exp_dir(exp_dir)
    if not (0.0 < offline_prob < 1.0):
        raise ValueError(f"offline_prob must be in (0, 1), got {offline_prob}")
    offline_cache = offline_cache.expanduser().resolve()
    if not (offline_cache / "chunk_transitions_train.pt").is_file():
        raise FileNotFoundError(f"Offline cache missing chunk_transitions_train.pt: {offline_cache}")

    tr_rot = rotate_train_slot(exp_dir, prefer_as_primary=False)
    ds_rot = rotate_dataset_slot(exp_dir)

    round_replays = list_round_online_replay_dirs(exp_dir)
    if not round_replays:
        raise RuntimeError(
            f"{exp_dir / 'rounds'} 中尚无任何含 dataset/online_replay/chunk_transitions_train.pt 的真机数据"
        )

    import torch

    weighted_rounds: list[tuple[str, Path, int, Path, int]] = []
    for round_name, replay_dir, n_ep, round_dir in round_replays:
        tx_path = replay_dir / "chunk_transitions_train.pt"
        n_tx = len(torch.load(tx_path, weights_only=False, map_location="cpu"))
        if n_tx <= 0:
            raise RuntimeError(f"轮次 {round_name} 的在线回放为空 (0 transitions): {tx_path}")
        weighted_rounds.append((round_name, replay_dir, n_ep, round_dir, n_tx))

    online_budget = 1.0 - offline_prob
    total_online_tx = sum(item[4] for item in weighted_rounds)
    online_each = online_budget / len(weighted_rounds)
    round_probs: dict[str, float] = {}

    mix_dir = exp_dir / "mix_current"
    if mix_dir.exists():
        shutil.rmtree(mix_dir)
    mix_dir.mkdir(parents=True, exist_ok=True)

    argv = ["--bucket", f"offline={offline_cache}"]
    prob_args = ["--prob", f"offline={offline_prob}"]
    for round_name, replay_dir, _, _, n_tx in weighted_rounds:
        bucket_name = f"online_{round_name}"
        prob_i = online_budget * (n_tx / total_online_tx)
        round_probs[bucket_name] = prob_i
        argv.extend(["--bucket", f"{bucket_name}={replay_dir.resolve()}"])
        prob_args.extend(["--prob", f"{bucket_name}={prob_i}"])
    argv.extend(prob_args)
    argv.extend(
        [
            "--reference",
            "offline",
            "--no-renorm",
            "--proprio-dim",
            str(proprio_dim),
            "--output-dir",
            str(mix_dir),
        ]
    )

    from evo_rlt.cli import prepare_mix_buckets

    saved_argv = list(sys.argv)
    try:
        sys.argv = ["evo-rlt-prepare-mix-buckets", *argv]
        prepare_mix_buckets.main()
    finally:
        sys.argv = saved_argv

    latest_round_dir = round_replays[-1][3]
    manifest_src = mix_dir / "mix_manifest.json"
    manifest_snapshot = latest_round_dir / "mix_manifest.json"
    shutil.copy2(manifest_src, manifest_snapshot)

    return {
        "exp_dir": str(exp_dir),
        "dataset_rotation": ds_rot,
        "train_rotation": tr_rot,
        "latest_round": latest_round_dir.name,
        "mix_snapshot": str(manifest_snapshot),
        "rounds": [(name, str(rdir), n_ep) for name, rdir, n_ep, _ in round_replays],
        "offline_prob": offline_prob,
        "online_each_prob": online_each,
        "online_total_transitions": total_online_tx,
        "round_probs": round_probs,
        "mix_dir": str(mix_dir),
    }


def _resolve_merge_sources(
    exp_dir: Path,
    round_specs: list[str],
) -> tuple[list[tuple[str, Path, Path | None, int]], list[Path]]:
    """Resolve and validate merge source specs as a contiguous suffix of rounds/ plus optional dataset_current."""
    if len(round_specs) < 2:
        raise ValueError("merge-rounds 至少需要指定 2 个源批次")

    all_rounds = list_round_dirs(exp_dir)
    by_name = {r.name: r for r in all_rounds}
    by_num: dict[int, list[Path]] = {}
    for r in all_rounds:
        m = ROUND_DIR_RE.fullmatch(r.name)
        if m is not None:
            by_num.setdefault(int(m.group(1)), []).append(r)

    sources: list[tuple[str, Path, Path | None, int]] = []
    selected_rounds: list[Path] = []
    seen_labels: set[str] = set()
    dataset_current_seen = False

    for raw in round_specs:
        spec = raw.strip()
        if not spec:
            raise ValueError("源批次名称不能为空")
        if dataset_current_seen:
            raise ValueError("dataset_current 若参与合并，必须放在 --rounds 列表的最后一位")
        if spec == "dataset_current":
            if "dataset_current" in seen_labels:
                raise ValueError("源批次列表中存在重复项: dataset_current")
            ds_dir = exp_dir / "dataset_current"
            valid, n_ep = is_valid_completed_dataset(ds_dir)
            if not valid:
                raise ValueError(f"dataset_current 无效或尚未落盘 (>=1 集): {ds_dir}")
            seen_labels.add("dataset_current")
            dataset_current_seen = True
            sources.append(("dataset_current", ds_dir, None, n_ep))
            continue

        matched: Path | None = by_name.get(spec)
        if matched is None:
            m = re.fullmatch(r"r0*(\d+)", spec)
            if m is not None:
                cands = by_num.get(int(m.group(1)), [])
                if len(cands) == 1:
                    matched = cands[0]
                elif len(cands) > 1:
                    raise ValueError(
                        f"短名称 {spec!r} 匹配到多个轮次目录 {[c.name for c in cands]}，请填写完整目录名"
                    )
        if matched is None:
            raise ValueError(f"找不到指定的轮次批次: {spec!r}")
        if matched.name in seen_labels:
            raise ValueError(f"源批次列表中存在重复项: {matched.name}")
        if (matched / "train").exists() or (matched / "policy").exists():
            raise ValueError(f"轮次 {matched.name} 已存在 train/ 或 policy/ 产物，拒绝合并以免破坏训练溯源")
        ds_dir = matched / "dataset"
        valid, n_ep = is_valid_completed_dataset(ds_dir)
        if not valid:
            raise ValueError(f"轮次 {matched.name} 的数据集无效 (0 集或缺少 meta/info.json): {ds_dir}")
        seen_labels.add(matched.name)
        selected_rounds.append(matched)
        sources.append((matched.name, ds_dir, matched, n_ep))

    if not selected_rounds:
        raise ValueError("merge-rounds 至少需要包含 1 个已归档轮次目录 (rounds/rXX_*)")

    expected_suffix = all_rounds[len(all_rounds) - len(selected_rounds) :]
    if selected_rounds != expected_suffix:
        raise ValueError(
            f"只能按时间顺序合并 rounds/ 末尾连续的未训练轮次；当前选中 {[r.name for r in selected_rounds]}，"
            f"期望末尾连续轮次 {[r.name for r in expected_suffix]}"
        )
    return sources, selected_rounds


def merge_rounds(
    exp_dir: Path,
    rounds: list[str],
    *,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Merge contiguous untrained trailing rounds (plus optional dataset_current) into one round losslessly."""
    exp_dir = resolve_exp_dir(exp_dir)
    sources, selected_rounds = _resolve_merge_sources(exp_dir, rounds)
    src_ds_dirs = [ds_dir for _, ds_dir, _, _ in sources]
    source_names = [label for label, _, _, _ in sources]

    # Verify coordinate frame / embodiment context parity across sources
    for rel in ("meta/embodiment_context.json", "online_replay/coordinate_frame.json"):
        flags = [(label, (ds / rel).is_file()) for label, ds, _, _ in sources]
        if any(present for _, present in flags):
            missing = [label for label, present in flags if not present]
            if missing:
                raise ValueError(f"{rel} 在部分源批次中缺失: {missing}，拒绝合并")
            ref_obj = json.loads((src_ds_dirs[0] / rel).read_text(encoding="utf-8"))
            for label, ds in zip(source_names[1:], src_ds_dirs[1:]):
                cur_obj = json.loads((ds / rel).read_text(encoding="utf-8"))
                if cur_obj != ref_obj:
                    raise ValueError(f"{rel} 在批次 {label} 中与 {source_names[0]} 不一致，拒绝合并")

    # Verify online_replay presence is all-or-none
    replay_flags = [(label, (ds / "online_replay" / "chunk_transitions_train.pt").is_file()) for label, ds, _, _ in sources]
    has_replay = all(present for _, present in replay_flags)
    if any(present for _, present in replay_flags) and not has_replay:
        missing = [label for label, present in replay_flags if not present]
        raise ValueError(f"online_replay/chunk_transitions_train.pt 在部分源批次中缺失: {missing}，拒绝合并")

    expected_episodes = sum(n_ep for _, _, _, n_ep in sources)
    expected_frames = sum(
        int(json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8")).get("total_frames", 0))
        for ds in src_ds_dirs
    )

    now_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stage_round = exp_dir / unique_name(exp_dir, f".merge_rounds_stage_{now_ts}")
    stage_ds = stage_round / "dataset"

    prev_hf_hub = os.environ.get("HF_HUB_OFFLINE")
    prev_hf_ds = os.environ.get("HF_DATASETS_OFFLINE")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    total_transitions: int | None = None
    try:
        stage_round.mkdir(parents=True, exist_ok=False)
        from lerobot.datasets.aggregate import aggregate_datasets

        aggregate_datasets(
            repo_ids=["local/eval_rebot"] * len(src_ds_dirs),
            aggr_repo_id="local/eval_rebot",
            roots=src_ds_dirs,
            aggr_root=stage_ds,
        )

        emb_src = src_ds_dirs[0] / "meta" / "embodiment_context.json"
        if emb_src.is_file():
            shutil.copy2(emb_src, stage_ds / "meta" / "embodiment_context.json")

        if has_replay:
            import torch

            replay_out = stage_ds / "online_replay"
            replay_out.mkdir(parents=True, exist_ok=True)
            cf_src = src_ds_dirs[0] / "online_replay" / "coordinate_frame.json"
            if cf_src.is_file():
                shutil.copy2(cf_src, replay_out / "coordinate_frame.json")

            merged_txs: list[Any] = []
            expected_tx_count = 0
            ep_offset = 0
            for label, ds_dir, _, n_ep in sources:
                tx_path = ds_dir / "online_replay" / "chunk_transitions_train.pt"
                txs = torch.load(tx_path, map_location="cpu", weights_only=False)
                expected_tx_count += len(txs)
                for t in txs:
                    t_new = dict(t)
                    raw_ep = t_new["episode_id"]
                    if isinstance(raw_ep, torch.Tensor):
                        old_ep = int(raw_ep.item())
                        new_ep_val: Any = torch.tensor(old_ep + ep_offset, dtype=torch.int64)
                    else:
                        old_ep = int(raw_ep)
                        new_ep_val = old_ep + ep_offset
                    if not (0 <= old_ep < n_ep):
                        raise ValueError(f"{label}: transition episode_id={old_ep} 超出范围 [0, {n_ep})")
                    for k, v in t_new.items():
                        if isinstance(v, torch.Tensor) and not torch.isfinite(v).all():
                            raise ValueError(f"{label}: transition 字段 {k!r} 含 NaN/Inf")
                    t_new["episode_id"] = new_ep_val
                    merged_txs.append(t_new)
                ep_offset += n_ep
            if len(merged_txs) != expected_tx_count:
                raise RuntimeError("合并后的 online_replay transition 数量校验失败")
            torch.save(merged_txs, replay_out / "chunk_transitions_train.pt")
            total_transitions = len(merged_txs)

        if any((ds / "critical_phase_intervals.json").is_file() for ds in src_ds_dirs):
            merged_intervals: list[dict[str, Any]] = []
            ep_offset = 0
            for _, ds_dir, _, n_ep in sources:
                cpi_path = ds_dir / "critical_phase_intervals.json"
                if cpi_path.is_file():
                    entries = json.loads(cpi_path.read_text(encoding="utf-8"))
                    if isinstance(entries, list):
                        for entry in entries:
                            if not isinstance(entry, dict):
                                continue
                            old_ep = entry.get("episode_index")
                            if isinstance(old_ep, int) and not isinstance(old_ep, bool) and 0 <= old_ep < n_ep:
                                e_new = dict(entry)
                                e_new["episode_index"] = old_ep + ep_offset
                                merged_intervals.append(e_new)
                ep_offset += n_ep
            (stage_ds / "critical_phase_intervals.json").write_text(
                json.dumps(merged_intervals, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        if any((ds / "recovery_frames.jsonl").is_file() for ds in src_ds_dirs):
            rf_out = stage_ds / "recovery_frames.jsonl"
            with rf_out.open("wb") as fout:
                for ds_dir in src_ds_dirs:
                    rf_src = ds_dir / "recovery_frames.jsonl"
                    if rf_src.is_file():
                        raw = rf_src.read_bytes()
                        fout.write(raw)
                        if raw and not raw.endswith(b"\n"):
                            fout.write(b"\n")

        log_entries: list[tuple[str, Path]] = []
        for label, _, round_dir, _ in sources:
            log_path = (round_dir / "dataset.log") if round_dir is not None else (exp_dir / "dataset_current.log")
            if log_path.is_file():
                log_entries.append((label, log_path))
        if log_entries:
            with (stage_round / "dataset.log").open("w", encoding="utf-8") as fout:
                for label, log_path in log_entries:
                    fout.write(f"# === merged from {label} ===\n")
                    txt = log_path.read_text(encoding="utf-8", errors="replace")
                    fout.write(txt)
                    if txt and not txt.endswith("\n"):
                        fout.write("\n")

        merged_info = json.loads((stage_ds / "meta" / "info.json").read_text(encoding="utf-8"))
        got_episodes = int(merged_info.get("total_episodes", 0) or 0)
        got_frames = int(merged_info.get("total_frames", 0) or 0)
        if got_episodes != expected_episodes or got_frames != expected_frames:
            raise RuntimeError(
                f"合并数据集数量不符: expected ({expected_episodes} ep, {expected_frames} frames), "
                f"got ({got_episodes} ep, {got_frames} frames)"
            )
    except Exception:
        if stage_round.exists():
            shutil.rmtree(stage_round, ignore_errors=True)
        raise
    finally:
        if prev_hf_hub is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_hub
        if prev_hf_ds is None:
            os.environ.pop("HF_DATASETS_OFFLINE", None)
        else:
            os.environ["HF_DATASETS_OFFLINE"] = prev_hf_ds

    first_match = ROUND_DIR_RE.fullmatch(selected_rounds[0].name)
    assert first_match is not None
    first_round_idx = int(first_match.group(1))
    last_ts = format_mtime_timestamp(src_ds_dirs[-1] / "meta" / "info.json")
    target_base = f"r{first_round_idx:02d}_{last_ts}"

    if backup_dir is None:
        archive_root = exp_dir.parent.parent / "archive"
        archive_root.mkdir(parents=True, exist_ok=True)
        bk_dir = archive_root / unique_name(archive_root, f"merge_backup_{now_ts}")
    else:
        bk_dir = backup_dir.expanduser().resolve()
        if bk_dir.exists():
            raise FileExistsError(f"备份目录已存在，拒绝覆盖: {bk_dir}")
    bk_dir.mkdir(parents=True, exist_ok=False)

    for label, _, round_dir, _ in sources:
        if round_dir is not None:
            shutil.move(str(round_dir), str(bk_dir / round_dir.name))
        else:
            shutil.move(str(exp_dir / "dataset_current"), str(bk_dir / "dataset_current"))
            cur_log = exp_dir / "dataset_current.log"
            if cur_log.is_file():
                shutil.move(str(cur_log), str(bk_dir / "dataset_current.log"))

    rounds_root = exp_dir / "rounds"
    final_name = unique_name(rounds_root, target_base)
    final_round_dir = rounds_root / final_name
    shutil.move(str(stage_round), str(final_round_dir))

    mix_dir = exp_dir / "mix_current"
    mix_invalidated = False
    if mix_dir.exists():
        shutil.rmtree(mix_dir)
        mix_invalidated = True

    return {
        "exp_dir": str(exp_dir),
        "merged_round": final_name,
        "merged_round_dir": str(final_round_dir),
        "source_names": source_names,
        "total_episodes": expected_episodes,
        "total_frames": expected_frames,
        "total_transitions": total_transitions,
        "backup_dir": str(bk_dir),
        "mix_invalidated": mix_invalidated,
    }


def promote_policy(exp_dir: Path) -> dict[str, Any]:
    """Promote train_current best checkpoint to policy_current and archive train + policy in the round."""
    exp_dir = resolve_exp_dir(exp_dir)
    train_dir = exp_dir / "train_current"
    best = _find_highest_checkpoint(train_dir)
    if best is None:
        raise FileNotFoundError(
            f"在 {train_dir / 'checkpoints'} 下未找到含 model.safetensors 的可用 checkpoint"
        )
    step, ckpt_model_dir = best
    ckpt_rel = ckpt_model_dir.relative_to(train_dir)

    tr_rot = rotate_train_slot(exp_dir, prefer_as_primary=True)
    final_train_dir = Path(tr_rot["dest"])
    final_ckpt_dir = (final_train_dir / ckpt_rel).resolve()
    round_name = tr_rot.get("round")
    round_dir = Path(tr_rot["round_dir"]) if tr_rot.get("round_dir") else None

    policy_current = exp_dir / "policy_current"
    _replace_dir_contents(final_ckpt_dir, policy_current)
    prov = _write_provenance(
        policy_current,
        exp_name=exp_dir.name,
        round_id=round_name,
        source_checkpoint=str(final_ckpt_dir),
        step=step,
    )

    round_policy_dir: Path | None = None
    if round_dir is not None:
        target_policy = round_dir / "policy"
        if target_policy.exists():
            ms = target_policy / "model.safetensors"
            old_ts = format_mtime_timestamp(ms) if ms.is_file() else format_mtime_timestamp(target_policy)
            prev_pol = unique_name(round_dir, f"policy_prev_{old_ts}")
            shutil.move(str(target_policy), str(round_dir / prev_pol))
        _replace_dir_contents(policy_current, target_policy)
        round_policy_dir = target_policy

    return {
        "exp_dir": str(exp_dir),
        "round": round_name,
        "step": step,
        "source_checkpoint": str(final_ckpt_dir),
        "policy_current": str(policy_current),
        "round_policy_dir": str(round_policy_dir) if round_policy_dir is not None else None,
        "train_rotation": tr_rot,
        "provenance": prov,
    }


def collect_status(exp_dir: Path) -> dict[str, Any]:
    """Inspect active slots and every round's dataset, mix, train, and policy state."""
    exp_dir = resolve_exp_dir(exp_dir)
    meta_path = exp_dir / "experiment.json"
    experiment_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    policy_current = exp_dir / "policy_current"
    prov_path = policy_current / "deployment_provenance.json"
    provenance = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else None
    ds_cur_valid, ds_cur_ep = is_valid_completed_dataset(exp_dir / "dataset_current")
    train_best = _find_highest_checkpoint(exp_dir / "train_current") if (exp_dir / "train_current").is_dir() else None

    rounds_info: list[dict[str, Any]] = []
    for r in list_round_dirs(exp_dir):
        ds_ok, ds_eps = is_valid_completed_dataset(r / "dataset")
        replay_ok = (r / "dataset" / "online_replay" / "chunk_transitions_train.pt").is_file()
        tr_best = _find_highest_checkpoint(r / "train") if (r / "train").is_dir() else None
        pol_prov_path = r / "policy" / "deployment_provenance.json"
        pol_prov = json.loads(pol_prov_path.read_text(encoding="utf-8")) if pol_prov_path.is_file() else None
        rounds_info.append(
            {
                "round": r.name,
                "dataset_valid": ds_ok,
                "episodes": ds_eps,
                "has_online_replay": replay_ok,
                "has_mix_manifest": (r / "mix_manifest.json").is_file(),
                "has_train": (r / "train").is_dir(),
                "train_step": tr_best[0] if tr_best is not None else None,
                "has_policy": (r / "policy" / "model.safetensors").is_file(),
                "policy_step": pol_prov.get("step") if isinstance(pol_prov, dict) else None,
            }
        )

    return {
        "name": exp_dir.name,
        "exp_dir": str(exp_dir),
        "experiment_meta": experiment_meta,
        "policy_current_ready": (policy_current / "model.safetensors").is_file(),
        "policy_provenance": provenance,
        "dataset_current_exists": (exp_dir / "dataset_current").exists(),
        "dataset_current_valid": ds_cur_valid,
        "dataset_current_episodes": ds_cur_ep,
        "mix_current_ready": (exp_dir / "mix_current" / "mix_manifest.json").is_file(),
        "train_current_exists": (exp_dir / "train_current").exists(),
        "train_current_step": train_best[0] if train_best is not None else None,
        "rounds": rounds_info,
    }


def list_experiments(workspace: Path = DEFAULT_WORKSPACE) -> dict[str, Any]:
    """List all experiments under workspace/experiments and report the active slug."""
    workspace = workspace.expanduser()
    active_link = workspace / "active"
    active_name = active_link.resolve().name if active_link.exists() else None
    exps_root = workspace / "experiments"
    items: list[dict[str, Any]] = []
    if exps_root.is_dir():
        for entry in sorted(exps_root.iterdir()):
            if not entry.is_dir():
                continue
            st = collect_status(entry)
            prov = st["policy_provenance"] or {}
            items.append(
                {
                    "name": entry.name,
                    "active": entry.name == active_name,
                    "rounds_count": len(st["rounds"]),
                    "latest_round": st["rounds"][-1]["round"] if st["rounds"] else None,
                    "policy_round": prov.get("round"),
                    "policy_step": prov.get("step"),
                    "note": (st["experiment_meta"] or {}).get("note", ""),
                }
            )
    return {
        "workspace": str(workspace),
        "active": active_name,
        "experiments": items,
    }


def _print_list_human(data: dict[str, Any]) -> None:
    print(f"Workspace: {data['workspace']} (active: {data['active'] or 'None'})")
    if not data["experiments"]:
        print("  (尚无实验)")
        return
    for item in data["experiments"]:
        mark = "*" if item["active"] else " "
        step = f"step={item['policy_step']}" if item["policy_step"] is not None else "base"
        pr = item["policy_round"] or "-"
        lr = item["latest_round"] or "-"
        note = f"  # {item['note']}" if item["note"] else ""
        print(
            f"  {mark} {item['name']:<28} rounds={item['rounds_count']} "
            f"latest={lr:<20} policy=({pr}, {step}){note}"
        )


def _print_status_human(st: dict[str, Any]) -> None:
    meta = st.get("experiment_meta") or {}
    prov = st.get("policy_provenance") or {}
    print(f"Experiment : {st['name']}")
    print(f"Path       : {st['exp_dir']}")
    if meta.get("note"):
        print(f"Note       : {meta['note']}")
    if meta.get("forked_from"):
        print(f"ForkedFrom : {meta['forked_from']} ({', '.join(meta.get('forked_rounds') or [])})")
    step_str = prov.get("step") if prov.get("step") is not None else "base"
    sha_str = (prov.get("model_sha256") or "")[:12]
    print(
        f"PolicyCur  : ready={st['policy_current_ready']} "
        f"round={prov.get('round') or '-'} step={step_str} sha256={sha_str or '-'}"
    )
    print(
        f"ActiveSlots: dataset_current(exists={st['dataset_current_exists']}, ep={st['dataset_current_episodes']}) | "
        f"mix_current={st['mix_current_ready']} | "
        f"train_current(exists={st['train_current_exists']}, step={st['train_current_step']})"
    )
    print(f"Rounds ({len(st['rounds'])}):")
    for r in st["rounds"]:
        print(
            f"  - {r['round']}: dataset={r['episodes']}ep replay={r['has_online_replay']} "
            f"mix={r['has_mix_manifest']} train={r['train_step']} policy={r['policy_step']}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Manage semantic HIL experiments, workspace/active symlink, and per-round folders."
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create/initialize experiments/<name> and optionally fork prior rounds")
    p_init.add_argument("name", help="Semantic experiment slug, e.g. rlt60k_hil_b030_m50")
    p_init.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p_init.add_argument("--base-policy", type=Path, default=Path(DEFAULT_BASE_POLICY))
    p_init.add_argument("--note", default="")
    p_init.add_argument("--fork-rounds-from", default=None)
    p_init.add_argument("--up-to-round", default=None)
    p_init.add_argument("--no-activate", action="store_true")
    p_init.add_argument("--reset-policy", action="store_true")

    p_use = sub.add_parser("use", help="Switch workspace/active symlink to experiments/<name>")
    p_use.add_argument("name")
    p_use.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)

    p_list = sub.add_parser("list", help="List all experiments under workspace/experiments")
    p_list.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p_list.add_argument("--json", action="store_true")

    p_prep = sub.add_parser("prepare-train", help="Rotate active slots and build mix_manifest in mix_current")
    p_prep.add_argument("--exp-dir", type=Path, default=None)
    p_prep.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p_prep.add_argument("--offline-cache", type=Path, default=Path(DEFAULT_OFFLINE_CACHE))
    p_prep.add_argument("--offline-prob", type=float, default=0.5)
    p_prep.add_argument("--proprio-dim", type=int, default=7)

    p_prom = sub.add_parser("promote-policy", help="Promote train_current best checkpoint and archive round train/policy")
    p_prom.add_argument("--exp-dir", type=Path, default=None)
    p_prom.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)

    p_merge = sub.add_parser(
        "merge-rounds",
        help="Merge contiguous untrained trailing rounds (plus optional dataset_current) into one round",
    )
    p_merge.add_argument("--exp-dir", type=Path, default=None)
    p_merge.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p_merge.add_argument("--rounds", nargs="+", required=True, help="Round specs (e.g. r02 r03 or r02 dataset_current)")
    p_merge.add_argument("--backup-dir", type=Path, default=None)

    p_stat = sub.add_parser("status", help="Inspect an experiment's active slots and rounds")
    p_stat.add_argument("--exp-dir", type=Path, default=None)
    p_stat.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    p_stat.add_argument("--json", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        res = init_experiment(
            args.name,
            workspace=args.workspace,
            base_policy=args.base_policy,
            note=args.note,
            fork_rounds_from=args.fork_rounds_from,
            up_to_round=args.up_to_round,
            activate=not args.no_activate,
            reset_policy=args.reset_policy,
        )
        print(
            f"[实验初始化完成] {res['name']} -> {res['exp_dir']} "
            f"(policy={res['action']}, forked_rounds={len(res['forked_rounds'])}, active={res['activated']})",
            flush=True,
        )
        return 0
    if args.command == "use":
        link = set_active_experiment(args.workspace, args.name)
        print(f"[切换实验成功] {link} -> experiments/{args.name}", flush=True)
        return 0
    if args.command == "list":
        data = list_experiments(args.workspace)
        if args.json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            _print_list_human(data)
        return 0
    if args.command == "prepare-train":
        exp_dir = args.exp_dir if args.exp_dir is not None else (args.workspace / "active")
        res = prepare_train(
            exp_dir,
            offline_cache=args.offline_cache,
            offline_prob=args.offline_prob,
            proprio_dim=args.proprio_dim,
        )
        print(
            f"[准备训练完成] {Path(res['exp_dir']).name} | 已纳入 {len(res['rounds'])} 轮真机数据 "
            f"(latest={res['latest_round']}, total_online_chunks={res['online_total_transitions']}, "
            f"offline={res['offline_prob']:.2f}) -> {res['mix_dir']}/mix_manifest.json",
            flush=True,
        )
        return 0
    if args.command == "merge-rounds":
        exp_dir = args.exp_dir if args.exp_dir is not None else (args.workspace / "active")
        res = merge_rounds(exp_dir, args.rounds, backup_dir=args.backup_dir)
        tx_note = f", tx={res['total_transitions']}" if res["total_transitions"] is not None else ""
        mix_note = "；已清理旧 mix_current，请重新执行 prepare-train" if res["mix_invalidated"] else ""
        print(
            f"[合并轮次完成] {Path(res['exp_dir']).name} | {res['source_names']} -> {res['merged_round']} "
            f"({res['total_episodes']} ep, {res['total_frames']} frames{tx_note}) | 备份: {res['backup_dir']}{mix_note}",
            flush=True,
        )
        return 0
    if args.command == "promote-policy":
        exp_dir = args.exp_dir if args.exp_dir is not None else (args.workspace / "active")
        res = promote_policy(exp_dir)
        print(
            f"[模型上线完成] {Path(res['exp_dir']).name} ({res['round'] or 'no-round'}) "
            f"step={res['step']} -> {res['policy_current']} "
            f"(sha256={res['provenance']['model_sha256'][:12]})",
            flush=True,
        )
        return 0
    if args.command == "status":
        exp_dir = args.exp_dir if args.exp_dir is not None else (args.workspace / "active")
        st = collect_status(exp_dir)
        if args.json:
            print(json.dumps(st, indent=2, ensure_ascii=False))
        else:
            _print_status_human(st)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
