from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from evo_rlt.adapters.lerobot.offline_dataset import save_transition_cache
from evo_rlt.cli.exp_cycle import (
    collect_status,
    init_experiment,
    list_experiments,
    prepare_train,
    promote_policy,
    resolve_exp_dir,
    rotate_dataset_slot,
    rotate_train_slot,
    set_active_experiment,
)
from evo_rlt.core.interfaces import ChunkTransition


def _write_dummy_policy(policy_dir: Path, val: float) -> None:
    from safetensors.torch import save_file

    policy_dir.mkdir(parents=True, exist_ok=True)
    (policy_dir / "config.json").write_text(json.dumps({"type": "rlt_ac"}), encoding="utf-8")
    save_file({"w": torch.full((2, 2), val)}, str(policy_dir / "model.safetensors"))


def _write_dummy_dataset(ds_dir: Path, episodes: int, mtime: float, n_transitions: int = 1) -> None:
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)
    info = ds_dir / "meta" / "info.json"
    info.write_text(json.dumps({"total_episodes": episodes, "total_frames": episodes * 10}), encoding="utf-8")
    os.utime(info, (mtime, mtime))

    replay_dir = ds_dir / "online_replay"
    if episodes > 0:
        tr = ChunkTransition(
            state_vec=torch.ones(10),
            exec_chunk=torch.zeros(2, 3),
            ref_chunk=torch.zeros(2, 3),
            reward_seq=torch.tensor([0.0, 1.0]),
            next_state_vec=torch.ones(10),
            next_ref_chunk=torch.zeros(2, 3),
            done=torch.tensor(True),
            intervention=torch.zeros(2),
            actual_steps=torch.tensor(2),
            source=torch.tensor(2),
            episode_id=torch.tensor(0),
            is_critical=torch.tensor(True),
        )
        save_transition_cache([tr] * n_transitions, replay_dir, "train")

    log_path = ds_dir.with_suffix(".log")
    log_path.write_text(f"episodes={episodes}\n", encoding="utf-8")


def _write_dummy_offline_cache(cache_dir: Path) -> None:
    tr = ChunkTransition(
        state_vec=torch.full((10,), 0.5),
        exec_chunk=torch.full((2, 3), 0.1),
        ref_chunk=torch.zeros(2, 3),
        reward_seq=torch.tensor([0.0, 1.0]),
        next_state_vec=torch.full((10,), 0.5),
        next_ref_chunk=torch.zeros(2, 3),
        done=torch.tensor(True),
        intervention=torch.zeros(2),
        actual_steps=torch.tensor(2),
        source=torch.tensor(1),
        episode_id=torch.tensor(0),
        is_critical=torch.tensor(True),
    )
    save_transition_cache([tr], cache_dir, "train")


def test_init_list_use_and_slug_validation(tmp_path: Path) -> None:
    ws = tmp_path / "runs" / "cube2box"
    base_pol = tmp_path / "base_policy"
    _write_dummy_policy(base_pol, val=1.0)

    with pytest.raises(ValueError):
        init_experiment("BadUpper", workspace=ws, base_policy=base_pol)
    with pytest.raises(ValueError):
        init_experiment("bad/slash", workspace=ws, base_policy=base_pol)

    res1 = init_experiment(
        "rlt60k_hil_b030_m50",
        workspace=ws,
        base_policy=base_pol,
        note="official baseline",
    )
    assert res1["action"] == "initialized"
    assert res1["activated"] is True
    assert (ws / "active").is_symlink()
    assert resolve_exp_dir(ws / "active") == (ws / "experiments" / "rlt60k_hil_b030_m50").resolve()

    res2 = init_experiment(
        "rlt60k_hil_b010_m50",
        workspace=ws,
        base_policy=base_pol,
        note="beta 0.1",
        activate=False,
    )
    assert res2["activated"] is False
    listed = list_experiments(ws)
    assert listed["active"] == "rlt60k_hil_b030_m50"
    assert [e["name"] for e in listed["experiments"]] == [
        "rlt60k_hil_b010_m50",
        "rlt60k_hil_b030_m50",
    ]

    set_active_experiment(ws, "rlt60k_hil_b010_m50")
    assert resolve_exp_dir(ws / "active") == (ws / "experiments" / "rlt60k_hil_b010_m50").resolve()
    assert list_experiments(ws)["active"] == "rlt60k_hil_b010_m50"


def test_rotate_dataset_slot_creates_round_folders_and_cleans_empty(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp_rot"
    exp_dir.mkdir()
    ds_cur = exp_dir / "dataset_current"

    # Empty/failed 0-episode shell is removed without creating rounds/
    _write_dummy_dataset(ds_cur, episodes=0, mtime=1_700_000_000)
    res0 = rotate_dataset_slot(exp_dir)
    assert res0["action"] == "cleaned_empty"
    assert not ds_cur.exists()
    assert not ds_cur.with_suffix(".log").exists()
    assert not (exp_dir / "rounds").exists()

    # Completed datasets archive into rounds/r01_<ts>/dataset, then rounds/r02_<ts>/dataset
    _write_dummy_dataset(ds_cur, episodes=10, mtime=1_700_000_100)
    res1 = rotate_dataset_slot(exp_dir)
    assert res1["action"] == "archived"
    assert res1["episodes"] == 10
    assert res1["round"] == f"r01_{res1['timestamp']}"
    assert (exp_dir / "rounds" / res1["round"] / "dataset" / "meta" / "info.json").is_file()
    assert (exp_dir / "rounds" / res1["round"] / "dataset.log").is_file()

    # Exact same mtime increments round index cleanly to r02_<ts>
    _write_dummy_dataset(ds_cur, episodes=5, mtime=1_700_000_100)
    res2 = rotate_dataset_slot(exp_dir)
    assert res2["action"] == "archived"
    assert res2["round"] == f"r02_{res2['timestamp']}"
    assert (exp_dir / "rounds" / res2["round"] / "dataset" / "meta" / "info.json").is_file()


def test_full_round_cycle_co_locates_rounds_and_handles_retrain_collision(tmp_path: Path) -> None:
    ws = tmp_path / "runs" / "cube2box"
    base_pol = tmp_path / "base_policy"
    offline_cache = tmp_path / "offline_cache"
    _write_dummy_policy(base_pol, val=1.0)
    _write_dummy_offline_cache(offline_cache)

    init_experiment("rlt60k_hil_b030_m50", workspace=ws, base_policy=base_pol, note="test")
    active = ws / "active"

    # Failed 0-ckpt train_current is cleaned, not archived
    failed_tr = active / "train_current"
    failed_tr.mkdir(parents=True)
    (active / "train_current.log").write_text("crashed\n", encoding="utf-8")
    assert rotate_train_slot(active)["action"] == "cleaned_empty"
    assert not failed_tr.exists()
    assert not (active / "train_current.log").exists()

    # Round 1 dataset -> prepare-train -> r01_<ts>/dataset + mix_manifest.json
    _write_dummy_dataset(active / "dataset_current", episodes=10, mtime=1_700_010_000)
    prep1 = prepare_train(active, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=2)
    r1 = prep1["latest_round"]
    assert r1.startswith("r01_")
    assert len(prep1["rounds"]) == 1
    r1_dir = active.resolve() / "rounds" / r1
    assert (r1_dir / "mix_manifest.json").is_file()
    manifest1 = json.loads((active / "mix_current" / "mix_manifest.json").read_text())
    assert manifest1["probs"]["offline"] == pytest.approx(0.5)
    assert manifest1["probs"][f"online_{r1}"] == pytest.approx(0.5)

    # Round 1 training -> promote-policy moves train_current & snapshots policy into rounds/r01_<ts>/
    ckpt_5k = active / "train_current" / "checkpoints" / "005000" / "pretrained_model"
    _write_dummy_policy(ckpt_5k, val=2.0)
    (active / "train_current.log").write_text("done r1 5k\n", encoding="utf-8")
    prom1 = promote_policy(active)
    assert prom1["step"] == 5000
    assert prom1["round"] == r1
    assert not (active / "train_current").exists()
    assert (r1_dir / "train" / "checkpoints" / "005000" / "pretrained_model" / "model.safetensors").is_file()
    assert (r1_dir / "train.log").is_file()
    assert (r1_dir / "policy" / "deployment_provenance.json").is_file()
    prov1 = json.loads((active / "policy_current" / "deployment_provenance.json").read_text())
    assert prov1["round"] == r1
    assert prov1["step"] == 5000

    # Retrain same round r01 collision preserves train_prev_* + policy_prev_* without loss
    ckpt_6k = active / "train_current" / "checkpoints" / "006000" / "pretrained_model"
    _write_dummy_policy(ckpt_6k, val=3.0)
    (active / "train_current.log").write_text("done r1 6k\n", encoding="utf-8")
    prom1b = promote_policy(active)
    assert prom1b["step"] == 6000
    assert any(p.name.startswith("train_prev_") for p in r1_dir.iterdir() if p.is_dir())
    assert any(p.name.startswith("policy_prev_") for p in r1_dir.iterdir() if p.is_dir())
    assert (r1_dir / "train" / "checkpoints" / "006000" / "pretrained_model" / "model.safetensors").is_file()

    # Round 2 dataset -> prepare-train creates r02_<ts> & balances K=2 online buckets (0.5 : 0.25 : 0.25)
    _write_dummy_dataset(active / "dataset_current", episodes=10, mtime=1_700_020_000)
    prep2 = prepare_train(active, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=2)
    r2 = prep2["latest_round"]
    assert r2.startswith("r02_")
    assert len(prep2["rounds"]) == 2
    manifest2 = json.loads((active / "mix_current" / "mix_manifest.json").read_text())
    assert manifest2["probs"]["offline"] == pytest.approx(0.5)
    assert manifest2["probs"][f"online_{r1}"] == pytest.approx(0.25)
    assert manifest2["probs"][f"online_{r2}"] == pytest.approx(0.25)

    st = collect_status(active)
    assert [r["round"] for r in st["rounds"]] == [r1, r2]
    assert st["rounds"][0]["train_step"] == 6000
    assert st["rounds"][1]["has_mix_manifest"] is True


def test_fork_rounds_from_copies_datasets_only_and_supports_up_to_round(tmp_path: Path) -> None:
    ws = tmp_path / "runs" / "cube2box"
    base1 = tmp_path / "base1"
    base2 = tmp_path / "base2"
    offline_cache = tmp_path / "offline_cache"
    _write_dummy_policy(base1, val=1.0)
    _write_dummy_policy(base2, val=9.0)
    _write_dummy_offline_cache(offline_cache)

    init_experiment("exp_src", workspace=ws, base_policy=base1)
    src_dir = ws / "experiments" / "exp_src"
    for ep_ts in (1_700_010_000, 1_700_020_000, 1_700_030_000):
        _write_dummy_dataset(src_dir / "dataset_current", episodes=5, mtime=ep_ts)
        prepare_train(src_dir, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=2)
    # Give r01 a train + policy dir to ensure fork skips train/policy
    r01_dir = sorted((src_dir / "rounds").iterdir())[0]
    _write_dummy_policy(r01_dir / "train" / "checkpoints" / "001000" / "pretrained_model", val=4.0)
    _write_dummy_policy(r01_dir / "policy", val=4.0)

    fork_res = init_experiment(
        "exp_fork",
        workspace=ws,
        base_policy=base2,
        fork_rounds_from="exp_src",
        up_to_round="r02",
        note="fork test",
    )
    assert len(fork_res["forked_rounds"]) == 2
    assert all(r.startswith(("r01_", "r02_")) for r in fork_res["forked_rounds"])
    fork_dir = ws / "experiments" / "exp_fork"
    fork_rounds = sorted((fork_dir / "rounds").iterdir())
    assert len(fork_rounds) == 2
    for fr in fork_rounds:
        assert (fr / "dataset" / "online_replay" / "chunk_transitions_train.pt").is_file()
        assert (fr / "dataset.log").is_file()
        assert not (fr / "train").exists()
        assert not (fr / "policy").exists()

    # Forked experiment uses base2 and starts Round 3 cleanly when recording another dataset
    _write_dummy_dataset(fork_dir / "dataset_current", episodes=5, mtime=1_700_040_000)
    prep_fork = prepare_train(fork_dir, offline_cache=offline_cache, offline_prob=0.3, proprio_dim=2)
    assert prep_fork["latest_round"].startswith("r03_")
    assert len(prep_fork["rounds"]) == 3


def test_rebot_record_fixed_dir_with_active_symlink_and_debug_isolation(tmp_path: Path, monkeypatch) -> None:
    from evo_rlt.cli import rebot_record

    repo_root = tmp_path / "repo"
    ws = repo_root / "runs" / "cube2box"
    exp_dir = ws / "experiments" / "rlt60k_hil_b030_m50"
    _write_dummy_policy(exp_dir / "policy_current", val=1.0)
    _write_dummy_dataset(exp_dir / "dataset_current", episodes=3, mtime=1_700_030_000)
    (ws / "active").symlink_to(Path("experiments") / "rlt60k_hil_b030_m50")

    dbg_root = tmp_path / "debug_out"
    plan = {
        "policy_type": "pi05",
        "vla_path": str(exp_dir / "policy_current"),
        "rl_token_path": None,
        "setup_json": str(repo_root / "setup.json"),
        "execution_blockers": [],
    }
    (repo_root / "setup.json").write_text(
        json.dumps({"cameras": [{"alias": "front", "port": 0, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG"}]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(rebot_record, "ROOT", repo_root)
    import evo_rlt.cli.rebot_plan as rp
    monkeypatch.setattr(rp, "recording_plan", lambda args, root: dict(plan))
    import evo_rlt.adapters.lerobot.record.runner as runner_mod
    monkeypatch.setattr(runner_mod, "prepare_lerobot_runtime", lambda **kw: None)
    import lerobot.configs.policies as lcp
    monkeypatch.setattr(lcp.PreTrainedConfig, "from_pretrained", staticmethod(lambda p: SimpleNamespace(pretrained_path=p, device="cpu")))
    import evo_rlt.adapters.lerobot.rebot.registered_arm as ra
    monkeypatch.setattr(ra, "registration", lambda role: {"interface": "can0"})
    import evo_rlt.adapters.lerobot.record.backend as bk
    captured_roots = []
    monkeypatch.setattr(bk, "record", lambda cfg: captured_roots.append(Path(cfg.dataset.root)))
    import evo_rlt.adapters.lerobot.record.common as cm
    monkeypatch.setattr(cm, "configure_logging", lambda *a, **kw: None)

    # 1. Smoke debug run with EVO_RLT_DEBUG_LOG_DIR must NOT rotate/touch active/dataset_current
    monkeypatch.setenv("EVO_RLT_DEBUG_LOG_DIR", str(dbg_root))
    rc = rebot_record.record_main(
        [
            "--execute",
            "--policy-path",
            "runs/cube2box/active/policy_current",
            "--data-root",
            "runs/cube2box/active",
            "--dataset-tag",
            "dataset_current",
            "--fixed-dataset-dir",
        ]
    )
    assert rc == 0
    assert len(captured_roots) == 1
    assert captured_roots[0].is_relative_to(dbg_root)
    assert (exp_dir / "dataset_current" / "meta" / "info.json").is_file()
    assert not (exp_dir / "rounds").exists()

    # 2. Normal fixed-dir execution through active symlink rotates dataset_current -> rounds/r01_<ts>/dataset
    monkeypatch.delenv("EVO_RLT_DEBUG_LOG_DIR")
    rc2 = rebot_record.record_main(
        [
            "--execute",
            "--policy-path",
            "runs/cube2box/active/policy_current",
            "--data-root",
            "runs/cube2box/active",
            "--dataset-tag",
            "dataset_current",
            "--fixed-dataset-dir",
        ]
    )
    assert rc2 == 0
    assert len(captured_roots) == 2
    assert captured_roots[1] == exp_dir.resolve() / "dataset_current"
    rounds = list((exp_dir / "rounds").iterdir())
    assert len(rounds) == 1 and rounds[0].name.startswith("r01_")
    assert (rounds[0] / "dataset" / "meta" / "info.json").is_file()
    assert (rounds[0] / "dataset.log").is_file()


def test_prepare_train_weights_online_rounds_by_transition_count(tmp_path: Path) -> None:
    ws = tmp_path / "runs" / "cube2box"
    base_pol = tmp_path / "base_policy"
    offline_cache = tmp_path / "offline_cache"
    _write_dummy_policy(base_pol, val=1.0)
    _write_dummy_offline_cache(offline_cache)

    init_experiment("exp_prop", workspace=ws, base_policy=base_pol)
    active = ws / "active"

    # Unequal rounds (3 vs 1 transitions) get 0.375 vs 0.125 under offline_prob=0.5
    _write_dummy_dataset(active / "dataset_current", episodes=10, mtime=1_700_010_000, n_transitions=3)
    prep1 = prepare_train(active, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=2)
    r1 = prep1["latest_round"]

    _write_dummy_dataset(active / "dataset_current", episodes=3, mtime=1_700_020_000, n_transitions=1)
    prep2 = prepare_train(active, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=2)
    r2 = prep2["latest_round"]

    assert prep2["online_total_transitions"] == 4
    manifest = json.loads((active / "mix_current" / "mix_manifest.json").read_text())
    assert manifest["probs"]["offline"] == pytest.approx(0.5)
    assert manifest["probs"][f"online_{r1}"] == pytest.approx(0.375)
    assert manifest["probs"][f"online_{r2}"] == pytest.approx(0.125)


def _create_real_lerobot_dataset(
    ds_dir: Path,
    episode_lengths: list[int],
    *,
    fps: int = 10,
    mtime: float = 1_700_050_000,
    coord_frame: dict | None = None,
    embodiment_ctx: dict | None = None,
    outcomes: list[str] | None = None,
    extra_uncommitted_cpi: bool = False,
) -> None:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["j0", "j1"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["j0", "j1"]},
    }
    ds = LeRobotDataset.create(
        repo_id="local/eval_rebot",
        fps=fps,
        root=ds_dir,
        robot_type="seeed_b601_rs_follower",
        features=features,
        use_videos=False,
    )
    txs: list[ChunkTransition] = []
    cpi: list[dict] = []
    for ep_idx, ep_len in enumerate(episode_lengths):
        for f_idx in range(ep_len):
            ds.add_frame(
                {
                    "observation.state": np.array([ep_idx + 0.1 * f_idx, 0.5], dtype=np.float32),
                    "action": np.array([ep_idx + 0.2 * f_idx, -0.5], dtype=np.float32),
                    "task": "Unscrew the light bulb",
                }
            )
        ds.save_episode()
        outcome = outcomes[ep_idx] if outcomes is not None else "success"
        cpi.append({"episode_index": ep_idx, "start_frame": 0, "end_frame": ep_len, "outcome": outcome})
        r_last = 1.0 if outcome == "success" else 0.0
        txs.append(
            ChunkTransition(
                state_vec=torch.full((10,), float(ep_idx + 1)),
                exec_chunk=torch.zeros(2, 3),
                ref_chunk=torch.zeros(2, 3),
                reward_seq=torch.tensor([0.0, r_last]),
                next_state_vec=torch.full((10,), float(ep_idx + 1)),
                next_ref_chunk=torch.zeros(2, 3),
                done=torch.tensor(True),
                intervention=torch.zeros(2),
                actual_steps=torch.tensor(2),
                source=torch.tensor(2),
                episode_id=torch.tensor(ep_idx, dtype=torch.int64),
                is_critical=torch.tensor(True),
            )
        )
    if extra_uncommitted_cpi:
        cpi.append(
            {
                "episode_index": len(episode_lengths),
                "start_frame": 0,
                "end_frame": 99,
                "outcome": "success",
            }
        )
    ds.finalize()

    replay_dir = ds_dir / "online_replay"
    save_transition_cache(txs, replay_dir, "train")
    if coord_frame is not None:
        (replay_dir / "coordinate_frame.json").write_text(json.dumps(coord_frame, indent=2) + "\n", encoding="utf-8")
    if embodiment_ctx is not None:
        (ds_dir / "meta" / "embodiment_context.json").write_text(json.dumps(embodiment_ctx, indent=2) + "\n", encoding="utf-8")
    (ds_dir / "critical_phase_intervals.json").write_text(json.dumps(cpi, indent=2) + "\n", encoding="utf-8")
    (ds_dir / "recovery_frames.jsonl").write_text(
        "".join(json.dumps({"ep": i}) + "\n" for i in range(len(episode_lengths))), encoding="utf-8"
    )
    info = ds_dir / "meta" / "info.json"
    os.utime(info, (mtime, mtime))


def test_rebot_record_resume_flags_and_no_rotation(tmp_path: Path, monkeypatch, capsys) -> None:
    from evo_rlt.cli import rebot_record

    repo_root = tmp_path / "repo"
    ws = repo_root / "runs" / "screw_bulb"
    exp_dir = ws / "experiments" / "rlt10k_hil"
    _write_dummy_policy(exp_dir / "policy_current", val=1.0)
    (ws / "active").symlink_to(Path("experiments") / "rlt10k_hil")

    plan = {
        "policy_type": "pi05",
        "vla_path": str(exp_dir / "policy_current"),
        "rl_token_path": None,
        "setup_json": str(repo_root / "setup.json"),
        "manual_profile_commissioned": False,
        "execution_blockers": [],
    }
    (repo_root / "setup.json").write_text(
        json.dumps({"cameras": [{"alias": "front", "port": 0, "width": 640, "height": 480, "fps": 30, "fourcc": "MJPG"}]}),
        encoding="utf-8",
    )

    monkeypatch.setattr(rebot_record, "ROOT", repo_root)
    import evo_rlt.cli.rebot_plan as rp
    monkeypatch.setattr(rp, "recording_plan", lambda args, root: dict(plan, execution_blockers=list(plan["execution_blockers"])))
    import evo_rlt.adapters.lerobot.record.runner as runner_mod
    monkeypatch.setattr(runner_mod, "prepare_lerobot_runtime", lambda **kw: None)
    import lerobot.configs.policies as lcp
    monkeypatch.setattr(lcp.PreTrainedConfig, "from_pretrained", classmethod(lambda cls, p: SimpleNamespace(pretrained_path=p, device="cpu")))
    import evo_rlt.adapters.lerobot.rebot.registered_arm as ra
    monkeypatch.setattr(ra, "registration", lambda role: {"interface": "can0"})
    import evo_rlt.adapters.lerobot.record.backend as bk
    captured_cfgs = []
    monkeypatch.setattr(bk, "record", lambda cfg: captured_cfgs.append(cfg))
    import evo_rlt.adapters.lerobot.record.common as cm
    monkeypatch.setattr(cm, "configure_logging", lambda *a, **kw: None)
    monkeypatch.delenv("EVO_RLT_DEBUG_LOG_DIR", raising=False)

    # 1. --resume without --fixed-dataset-dir must fail
    with pytest.raises(SystemExit):
        rebot_record.record_main(
            ["--validate", "--resume", "--policy-path", "runs/screw_bulb/active/policy_current"]
        )

    # 2. --validate --resume with missing dataset reports clear blocker
    rc = rebot_record.record_main(
        [
            "--validate",
            "--resume",
            "--fixed-dataset-dir",
            "--policy-path",
            "runs/screw_bulb/active/policy_current",
            "--data-root",
            "runs/screw_bulb/active",
            "--dataset-tag",
            "dataset_current",
        ]
    )
    assert rc == 0
    out_missing = json.loads(capsys.readouterr().out)
    assert out_missing["resume"] is True
    assert out_missing["execution_ready"] is False
    assert any("no completed dataset" in b for b in out_missing["execution_blockers"])

    # 3. With completed dataset_current, --validate --resume is ready and reports existing episodes
    _write_dummy_dataset(exp_dir / "dataset_current", episodes=3, mtime=1_700_030_000)
    rc2 = rebot_record.record_main(
        [
            "--validate",
            "--resume",
            "--fixed-dataset-dir",
            "--policy-path",
            "runs/screw_bulb/active/policy_current",
            "--data-root",
            "runs/screw_bulb/active",
            "--dataset-tag",
            "dataset_current",
        ]
    )
    assert rc2 == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["resume"] is True
    assert out_ok["execution_ready"] is True
    assert out_ok["resume_existing_episodes"] == 3

    # 4. --execute --resume skips rotate_dataset_slot, keeps rounds/ empty, sets cfg.resume=True
    rc3 = rebot_record.record_main(
        [
            "--execute",
            "--resume",
            "--fixed-dataset-dir",
            "--episodes",
            "2",
            "--policy-path",
            "runs/screw_bulb/active/policy_current",
            "--data-root",
            "runs/screw_bulb/active",
            "--dataset-tag",
            "dataset_current",
        ]
    )
    assert rc3 == 0
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].resume is True
    assert Path(captured_cfgs[0].dataset.root) == exp_dir.resolve() / "dataset_current"
    assert not (exp_dir / "rounds").exists()
    assert (exp_dir / "dataset_current" / "meta" / "info.json").is_file()


def test_lerobot_resume_preserves_episodes_replay_and_critical_phases(tmp_path: Path) -> None:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from evo_rlt.adapters.lerobot.record.intervals import CriticalPhaseTracker

    ds_dir = tmp_path / "ds_resume"
    _create_real_lerobot_dataset(
        ds_dir,
        episode_lengths=[4, 3],
        outcomes=["success", "failure"],
        extra_uncommitted_cpi=True,
    )

    resumed = LeRobotDataset.resume("local/eval_rebot", root=ds_dir)
    assert resumed.num_episodes == 2
    cpi_path = ds_dir / "critical_phase_intervals.json"
    tracker = CriticalPhaseTracker(cpi_path)
    loaded = tracker.load_existing(max_episode_index=resumed.num_episodes)
    assert loaded == 2

    tracker.on_episode_start(resumed.num_episodes)
    tracker.toggle(0)
    for f_idx in range(5):
        resumed.add_frame(
            {
                "observation.state": np.array([2.0 + 0.1 * f_idx, 0.5], dtype=np.float32),
                "action": np.array([2.0 + 0.2 * f_idx, -0.5], dtype=np.float32),
                "task": "Unscrew the light bulb",
            }
        )
    resumed.save_episode()
    tracker.mark_success(5)
    tracker.on_episode_end(5)
    resumed.finalize()

    check = LeRobotDataset("local/eval_rebot", root=ds_dir)
    assert check.num_episodes == 3
    assert len(check) == 12
    assert [int(check[i]["episode_index"]) for i in (0, 4, 7, 11)] == [0, 1, 2, 2]

    saved_cpi = json.loads(cpi_path.read_text(encoding="utf-8"))
    assert [(x["episode_index"], x["end_frame"], x["outcome"]) for x in saved_cpi] == [
        (0, 4, "success"),
        (1, 3, "failure"),
        (2, 5, "success"),
    ]


def test_merge_rounds_merges_real_lerobot_datasets_replay_and_backs_up(tmp_path: Path) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from evo_rlt.cli.exp_cycle import merge_rounds

    ws = tmp_path / "runs" / "screw_bulb"
    base_pol = tmp_path / "base_policy"
    offline_cache = tmp_path / "offline_cache"
    _write_dummy_policy(base_pol, val=1.0)
    _write_dummy_offline_cache(offline_cache)
    init_experiment("rlt10k_hil", workspace=ws, base_policy=base_pol)
    exp_dir = resolve_exp_dir(ws / "active")

    cf = {"schema": "evo-rlt.rebot-context.v1", "coordinates": {"offset": [0.0] * 7}}
    r01_dir = exp_dir / "rounds" / "r01_20261221_100000"
    r02_dir = exp_dir / "rounds" / "r02_20261221_101000"
    cur_dir = exp_dir / "dataset_current"
    _create_real_lerobot_dataset(
        r01_dir / "dataset", [3, 4], mtime=1_700_050_000, coord_frame=cf, embodiment_ctx=cf,
        outcomes=["success", "success"], extra_uncommitted_cpi=True,
    )
    (r01_dir / "dataset.log").write_text("log r01\n", encoding="utf-8")
    _create_real_lerobot_dataset(
        r02_dir / "dataset", [5], mtime=1_700_050_600, coord_frame=cf, embodiment_ctx=cf,
        outcomes=["success"],
    )
    (r02_dir / "dataset.log").write_text("log r02\n", encoding="utf-8")
    _create_real_lerobot_dataset(
        cur_dir, [2], mtime=1_700_051_200, coord_frame=cf, embodiment_ctx=cf,
        outcomes=["failure"],
    )
    (exp_dir / "dataset_current.log").write_text("log cur\n", encoding="utf-8")

    # Seed stale mix_current to verify invalidation
    (exp_dir / "mix_current").mkdir(parents=True, exist_ok=True)
    (exp_dir / "mix_current" / "mix_manifest.json").write_text("{}", encoding="utf-8")

    # Guard checks: non-contiguous, duplicate, trained round, mismatched frame
    with pytest.raises(ValueError, match="末尾连续"):
        merge_rounds(exp_dir, ["r01", "dataset_current"])
    with pytest.raises(ValueError, match="重复"):
        merge_rounds(exp_dir, ["r01", "r01"])
    (r02_dir / "train").mkdir()
    with pytest.raises(ValueError, match="train/"):
        merge_rounds(exp_dir, ["r01", "r02"])
    (r02_dir / "train").rmdir()

    bad_cf = {"schema": "evo-rlt.rebot-context.v1", "coordinates": {"offset": [1.0] * 7}}
    (cur_dir / "online_replay" / "coordinate_frame.json").write_text(json.dumps(bad_cf), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        merge_rounds(exp_dir, ["r01", "r02", "dataset_current"])
    (cur_dir / "online_replay" / "coordinate_frame.json").write_text(json.dumps(cf), encoding="utf-8")

    # Perform real merge
    res = merge_rounds(exp_dir, ["r01", "r02", "dataset_current"])
    assert res["total_episodes"] == 4
    assert res["total_frames"] == 14
    assert res["total_transitions"] == 4
    assert res["mix_invalidated"] is True
    assert not (exp_dir / "mix_current").exists()
    assert not (exp_dir / "dataset_current").exists()
    assert not (exp_dir / "dataset_current.log").exists()
    assert res["merged_round"].startswith("r01_")
    assert [p.name for p in (exp_dir / "rounds").iterdir()] == [res["merged_round"]]

    merged_ds_dir = Path(res["merged_round_dir"]) / "dataset"
    ds_loaded = LeRobotDataset("local/eval_rebot", root=merged_ds_dir)
    assert ds_loaded.num_episodes == 4
    assert len(ds_loaded) == 14
    assert [int(ds_loaded[i]["episode_index"]) for i in (0, 3, 7, 12, 13)] == [0, 1, 2, 3, 3]

    txs = torch.load(merged_ds_dir / "online_replay" / "chunk_transitions_train.pt", weights_only=False)
    assert [int(t["episode_id"].item()) for t in txs] == [0, 1, 2, 3]
    assert [float(t["reward_seq"].sum().item()) for t in txs] == [1.0, 1.0, 1.0, 0.0]

    cpi = json.loads((merged_ds_dir / "critical_phase_intervals.json").read_text(encoding="utf-8"))
    assert [(x["episode_index"], x["end_frame"], x["outcome"]) for x in cpi] == [
        (0, 3, "success"),
        (1, 4, "success"),
        (2, 5, "success"),
        (3, 2, "failure"),
    ]
    assert len((merged_ds_dir / "recovery_frames.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    log_txt = (Path(res["merged_round_dir"]) / "dataset.log").read_text(encoding="utf-8")
    assert "log r01" in log_txt and "log r02" in log_txt and "log cur" in log_txt

    # Originals intact in backup
    bk_dir = Path(res["backup_dir"])
    assert sorted(p.name for p in bk_dir.iterdir()) == [
        "dataset_current",
        "dataset_current.log",
        "r01_20261221_100000",
        "r02_20261221_101000",
    ]

    # prepare_train sees exactly 1 round with 50:50 probs
    prep = prepare_train(exp_dir, offline_cache=offline_cache, offline_prob=0.5, proprio_dim=3)
    assert len(prep["rounds"]) == 1
    manifest = json.loads((exp_dir / "mix_current" / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["probs"] == {"offline": 0.5, f"online_{res['merged_round']}": 0.5}
