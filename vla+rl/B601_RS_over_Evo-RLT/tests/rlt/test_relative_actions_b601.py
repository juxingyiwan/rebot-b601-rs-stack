from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.utils.constants import ACTION, OBS_STATE, POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME

from evo_rlt.adapters.lerobot import register
from evo_rlt.adapters.lerobot.policies.configuration_rlt_ac import ChunkACPolicyConfig
from evo_rlt.adapters.lerobot.policies.dataset_rlt_ac import ChunkTransitionDataset
from evo_rlt.adapters.lerobot.policies.modeling_rlt_ac import ChunkACPolicy
from evo_rlt.adapters.lerobot.policies.relative_action_processor import (
    B601_JOINT_ACTION_NAMES,
    B601_ROBOT_TYPE,
    B601_STATE_TO_ACTION_SCALE,
    EvoRLTAbsoluteActionsProcessorStep,
    EvoRLTRelativeActionsProcessorStep,
    compute_scaled_relative_action_stats,
    reconnect_relative_absolute_steps,
)
from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
    WallOSS05Config,
    adapt_wall_oss_05_raw_config,
)
from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy
from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
    make_wall_oss_05_pre_post_processors,
)
from evo_rlt.adapters.lerobot.record.annotations import SOURCE_HUMAN
from evo_rlt.adapters.lerobot.record.hil import (
    ACPInferenceConfig,
    _predict_policy_action_with_acp_inference,
)
from evo_rlt.adapters.lerobot.record.online_replay import RecordingOnlineReplay


def _build_tiny_qwen_assets(asset_dir: Path) -> int:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import AddedToken, Qwen2TokenizerFast, Qwen2VLImageProcessor
    from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor as _ProcCls
    import transformers as _tf

    video_proc_cls = getattr(_tf, "Qwen2_5_VLVideoProcessor", None) or getattr(_tf, "Qwen2VLVideoProcessor", None)
    if video_proc_cls is None:
        from transformers.models.qwen2_5_vl.video_processing_qwen2_5_vl import (
            Qwen2_5_VLVideoProcessor as video_proc_cls,
        )

    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|image_pad|>": 5,
        "<|video_pad|>": 6,
    }
    words = [
        "system", "user", "assistant", "You", "are", "a", "helpful", "assistant.",
        "Observation:", "front", "view:", "right", "wrist", "face", "view",
        "Instruction:", "Predict", "the", "next", "action", "in", "robot", "action.",
        "Proprioception:", "Unscrew", "light", "bulb",
    ]
    next_id = len(vocab)
    for word in words:
        if word not in vocab:
            vocab[word] = next_id
            next_id += 1
    while next_id < 64:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1

    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_obj.pre_tokenizer = WhitespaceSplit()
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<|endoftext|>",
        bos_token="<|endoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=[
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|vision_start|>", special=True),
            AddedToken("<|vision_end|>", special=True),
            AddedToken("<|image_pad|>", special=True),
            AddedToken("<|video_pad|>", special=True),
        ],
    )
    image_processor = Qwen2VLImageProcessor(
        size={"shortest_edge": 28 * 28, "longest_edge": 28 * 28},
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
    )
    processor = _ProcCls(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_proc_cls(),
        chat_template="{{ messages }}",
    )
    asset_dir.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(asset_dir)
    return 65


def _tiny_raw_vlm_config(action_token_id: int = 65, vocab_size: int = 128) -> dict:
    rope_scaling = {"type": "default", "mrope_section": [2, 3, 3]}
    text_cfg = {
        "model_type": "qwen2_5_vl_text",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "attention_dropout": 0.0,
        "max_position_embeddings": 1024,
        "rope_theta": 1000000.0,
        "rope_scaling": rope_scaling,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    vision_cfg = {
        "model_type": "qwen2_5_vl",
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_heads": 2,
        "in_chans": 3,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "tokens_per_second": 2,
        "window_size": 28,
        "fullatt_block_indexes": [0],
        "out_hidden_size": 32,
    }
    return {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen2_5_vl",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "attention_dropout": 0.0,
        "max_position_embeddings": 1024,
        "rope_theta": 1000000.0,
        "rope_scaling": rope_scaling,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "image_token_id": 5,
        "video_token_id": 6,
        "vision_start_token_id": 3,
        "vision_end_token_id": 4,
        "action_token_id": action_token_id,
        "action_hidden_size": 16,
        "dim_inputs": [32, 16],
        "experts": [
            {"hidden_size": 32, "intermediate_size": 64},
            {"hidden_size": 16, "intermediate_size": 32},
        ],
        "noise_scheduler": {"s": 0.999, "time_shift": 1.0},
        "text_config": text_cfg,
        "vision_config": vision_cfg,
    }


def _b601_features_and_stats(action_q_low: float = -20.0, action_q_high: float = 20.0):
    input_features = {
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 28, 28)),
    }
    output_features = {
        ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    act_q01 = torch.full((7,), action_q_low)
    act_q99 = torch.full((7,), action_q_high)
    act_q01[6] = 0.0
    act_q99[6] = 50.0
    dataset_stats = {
        OBS_STATE: {
            "q01": torch.full((7,), -100.0),
            "q99": torch.full((7,), 300.0),
            "min": torch.full((7,), -120.0),
            "max": torch.full((7,), 320.0),
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        ACTION: {
            "q01": act_q01,
            "q99": act_q99,
            "min": act_q01,
            "max": act_q99,
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        "observation.images.front": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
        "observation.images.side": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
    }
    return input_features, output_features, dataset_stats


def _make_b601_rel_pipeline(norm_q_low: float = -20.0, norm_q_high: float = 20.0):
    input_features, output_features, stats = _b601_features_and_stats(norm_q_low, norm_q_high)
    rel_step = EvoRLTRelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper"],
        action_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
    )
    norm_step = NormalizerProcessorStep(
        features={**input_features, **output_features},
        norm_map={
            FeatureType.VISUAL: NormalizationMode.IDENTITY,
            FeatureType.STATE: NormalizationMode.QUANTILES,
            FeatureType.ACTION: NormalizationMode.QUANTILES,
        },
        stats=stats,
    )
    unnorm_step = UnnormalizerProcessorStep(
        features=output_features,
        norm_map={FeatureType.ACTION: NormalizationMode.QUANTILES},
        stats=stats,
    )
    abs_step = EvoRLTAbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)
    pre = PolicyProcessorPipeline(steps=[rel_step, norm_step], name=POLICY_PREPROCESSOR_DEFAULT_NAME)
    post = PolicyProcessorPipeline(
        steps=[unnorm_step, abs_step],
        name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    reconnect_relative_absolute_steps(pre, post)
    return pre, post, rel_step


def test_b601_scale_conversion_and_gripper_exclusion():
    scale = torch.tensor(B601_STATE_TO_ACTION_SCALE, dtype=torch.float32)
    rel_step = EvoRLTRelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=["gripper"],
        action_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
    )
    abs_step = EvoRLTAbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)
    pre = PolicyProcessorPipeline(steps=[rel_step], name="pre")
    post = PolicyProcessorPipeline(
        steps=[abs_step],
        name="post",
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )

    q_phys = torch.tensor([[10.0, 25.0, 40.0, -30.0, 15.0, 60.0, 120.0]], dtype=torch.float32)
    # Stationary arm + moved gripper target (180 deg follower -> 30 deg cmd).
    a_cmd = (q_phys / scale).unsqueeze(1).repeat(1, 32, 1)
    a_cmd[:, :, 6] = 30.0
    a_cmd[:, 1:, 0] += 2.5
    a_cmd[:, 1:, 2] -= 4.0  # -4 in command space for inverted elbow_flex

    out_pre = pre({OBS_STATE: q_phys, ACTION: a_cmd})
    rel = out_pre[ACTION]
    # Stationary frame k=0 has exact zero delta on all 6 arm joints (including inverted joints 2,3,4).
    assert torch.allclose(rel[:, 0, :6], torch.zeros(1, 6), atol=1e-5)
    assert torch.allclose(rel[:, 1:, 0], torch.full((1, 31), 2.5), atol=1e-5)
    assert torch.allclose(rel[:, 1:, 2], torch.full((1, 31), -4.0), atol=1e-5)
    # Gripper must stay absolute command value (30.0), not relative to state (120.0 or 20.0).
    assert torch.allclose(rel[:, :, 6], torch.full((1, 32), 30.0), atol=1e-5)

    # Round-trip recovery to exact driver commands.
    recovered = post(rel)
    assert torch.allclose(recovered, a_cmd, atol=1e-5)


def test_compute_scaled_relative_action_stats_and_no_disk_mutation(tmp_path: Path, monkeypatch):
    register()
    import lerobot.datasets.factory as ds_factory
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    scale = np.asarray(B601_STATE_TO_ACTION_SCALE, dtype=np.float32)
    # Episode 0 has length 4 (< chunk_size=6) to verify tail-clamping behavior; Episode 1 has length 10.
    ep0_states = np.tile(np.array([10.0, 20.0, 30.0, -40.0, 12.0, 50.0, 180.0], dtype=np.float32), (4, 1))
    ep1_states = np.tile(np.array([-5.0, 35.0, 60.0, -25.0, -8.0, 90.0, 240.0], dtype=np.float32), (10, 1))
    states = np.concatenate([ep0_states, ep1_states], axis=0)
    actions = states / scale[None, :]
    actions[:, 0] += 3.0  # Constant +3 deg command offset in pan
    actions[:, 2] -= 5.0  # Constant -5 deg command offset in elbow_flex
    actions[:, 6] = np.linspace(10.0, 40.0, len(states), dtype=np.float32)
    episode_index = np.array([0] * 4 + [1] * 10, dtype=np.int64)

    features = {
        OBS_STATE: {"dtype": "float32", "shape": (7,), "names": list(B601_JOINT_ACTION_NAMES)},
        ACTION: {"dtype": "float32", "shape": (7,), "names": list(B601_JOINT_ACTION_NAMES)},
    }
    stats = compute_scaled_relative_action_stats(
        hf_dataset={OBS_STATE: states, ACTION: actions, "episode_index": episode_index},
        features=features,
        chunk_size=6,
        exclude_joints=["gripper"],
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
    )
    assert np.allclose(stats["mean"][:6], [3.0, 0.0, -5.0, 0.0, 0.0, 0.0], atol=1e-4)
    assert np.isclose(stats["min"][6], 10.0, atol=1e-4)
    assert np.isclose(stats["max"][6], 40.0, atol=1e-4)

    # Verify registry.make_dataset injects scaled relative stats in memory without writing stats.json on disk.
    sentinel = tmp_path / "stats.json"
    orig_bytes = b'{"action":{"q01":[-100]}}'
    sentinel.write_bytes(orig_bytes)

    class _FakeInnerDataset:
        def __init__(self, *_args, **_kwargs):
            self.hf_dataset = {OBS_STATE: states, ACTION: actions, "episode_index": episode_index}
            self.meta = SimpleNamespace(
                robot_type=B601_ROBOT_TYPE,
                features=features,
                camera_keys=[],
                stats={ACTION: {"min": np.full(7, -999.0)}, OBS_STATE: {"min": np.zeros(7)}},
            )

    monkeypatch.setattr(ds_factory, "LeRobotDatasetMetadata", lambda *a, **kw: SimpleNamespace(features=features, fps=30))
    monkeypatch.setattr(ds_factory, "resolve_delta_timestamps", lambda *_a, **_kw: None)
    monkeypatch.setattr(ds_factory, "LeRobotDataset", _FakeInnerDataset)

    for policy_cfg in (
        WallOSS05Config(use_relative_actions=True, chunk_size=6, n_action_steps=6),
        PI05Config(use_relative_actions=True, chunk_size=6, n_action_steps=6),
    ):
        train_cfg = SimpleNamespace(
            dataset=SimpleNamespace(
                repo_id="rebot/fake_b601",
                root=str(tmp_path),
                episodes=None,
                revision=None,
                video_backend="pyav",
                streaming=False,
                use_imagenet_stats=False,
                image_transforms=SimpleNamespace(enable=False),
            ),
            num_workers=0,
            tolerance_s=0.04,
            policy=policy_cfg,
        )
        ds = ds_factory.make_dataset(train_cfg)
        assert ds.meta.stats[ACTION]["mean"].shape == (7,)
        assert np.allclose(ds.meta.stats[ACTION]["mean"][:6], [3.0, 0.0, -5.0, 0.0, 0.0, 0.0], atol=1e-4)
        assert np.isclose(ds.meta.stats[ACTION]["min"][6], 10.0, atol=1e-4)
        assert policy_cfg._evo_rlt_state_to_action_scale == list(B601_STATE_TO_ACTION_SCALE)
        assert policy_cfg.action_feature_names == list(B601_JOINT_ACTION_NAMES)
        assert sentinel.read_bytes() == orig_bytes


def test_wall_oss_05_relative_save_load_forward_and_no_drift_rollout(tmp_path: Path, monkeypatch):
    register()
    raw_dir = tmp_path / "raw_wall"
    action_token_id = _build_tiny_qwen_assets(raw_dir)
    raw_vlm = _tiny_raw_vlm_config(action_token_id=action_token_id, vocab_size=128)
    (raw_dir / "config.json").write_text(json.dumps(raw_vlm, indent=2), encoding="utf-8")

    from lerobot.configs.policies import PreTrainedConfig

    raw_cli_cfg = PreTrainedConfig.from_pretrained(raw_dir, cli_overrides=["--use_relative_actions=true"])
    assert isinstance(raw_cli_cfg, WallOSS05Config) and raw_cli_cfg.use_relative_actions is True

    input_features, output_features, dataset_stats = _b601_features_and_stats(-20.0, 20.0)
    cfg = WallOSS05Config(
        pretrained_name_or_path=str(raw_dir),
        dtype="float32",
        vlm_config=adapt_wall_oss_05_raw_config(raw_vlm),
        input_features=input_features,
        output_features=output_features,
        chunk_size=32,
        n_action_steps=5,
        device="cpu",
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        action_feature_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
    )
    policy = WallOSS05Policy(cfg)
    pre, post = make_wall_oss_05_pre_post_processors(cfg, dataset_stats=dataset_stats)

    # Real forward pass in relative mode before saving.
    sample = {
        OBS_STATE: torch.tensor([10.0, 20.0, 40.0, -30.0, 5.0, 60.0, 120.0], dtype=torch.float32),
        "observation.images.front": torch.rand(3, 28, 28),
        "observation.images.side": torch.rand(3, 28, 28),
        "task": "Unscrew light bulb",
        ACTION: torch.tensor([12.0, 18.0, -43.0, 27.0, -3.0, 65.0, 32.0], dtype=torch.float32)
        .view(1, 1, 7)
        .expand(1, 32, 7)
        .clone(),
    }
    loss, metrics = policy.forward(pre(sample))
    assert torch.isfinite(loss) and "flow_loss" in metrics

    saved_dir = tmp_path / "saved_wall_rel"
    policy.save_pretrained(saved_dir)
    pre.save_pretrained(saved_dir)
    post.save_pretrained(saved_dir)

    from lerobot.policies.factory import make_pre_post_processors

    reloaded_policy = WallOSS05Policy.from_pretrained(saved_dir)
    reloaded_pre, reloaded_post = make_pre_post_processors(reloaded_policy.config, pretrained_path=saved_dir)
    assert any(isinstance(s, EvoRLTRelativeActionsProcessorStep) and s.enabled for s in reloaded_pre.steps)
    assert any(isinstance(s, EvoRLTAbsoluteActionsProcessorStep) and s.enabled for s in reloaded_post.steps)

    # Verify normalized constant chunk outputs do NOT drift as robot state moves across ticks 0..4!
    # Output norm rel = +0.5 on [-20, 20] => raw relative = +10.0 on arm joints; dim 6 norm 0.0 on [0, 50] => 25.0.
    pred_calls = []

    def fake_predict_action_chunk(batch, **_kwargs):
        pred_calls.append(batch[OBS_STATE].clone())
        chunk = torch.zeros((1, 32, 26), dtype=torch.float32)
        chunk[:, :, :6] = 0.5
        chunk[:, :, 6] = 0.0
        return chunk

    monkeypatch.setattr(reloaded_policy, "predict_action_chunk", fake_predict_action_chunk)
    reloaded_policy.reset()
    reloaded_pre.reset()
    reloaded_post.reset()

    outputs = []
    for tick in range(6):
        obs = {
            OBS_STATE: torch.tensor(
                [10.0 + tick * 2.0, 20.0, 40.0 + tick * 3.0, -30.0, 5.0, 60.0, 120.0 + tick * 6.0],
                dtype=torch.float32,
            ),
            "observation.images.front": torch.rand(3, 28, 28),
            "observation.images.side": torch.rand(3, 28, 28),
            "task": "Unscrew light bulb",
        }
        act = reloaded_policy.select_action(reloaded_pre(obs))
        outputs.append(reloaded_post(act).squeeze(0))

    # Ticks 0..4 came from chunk 0 -> ALL anchored to tick 0 state, NOT drifting with tick 1..4!
    expected_chunk0 = torch.tensor([10.0 + 10.0, 20.0 + 10.0, -40.0 + 10.0, 30.0 + 10.0, -5.0 + 10.0, 60.0 + 10.0, 25.0])
    for tick in range(5):
        assert torch.allclose(outputs[tick], expected_chunk0, atol=1e-4), f"drift at tick {tick}: {outputs[tick]}"

    # Tick 5 triggers new chunk -> anchored to tick 5 state!
    assert len(pred_calls) == 2
    expected_chunk1 = torch.tensor([20.0 + 10.0, 20.0 + 10.0, -55.0 + 10.0, 30.0 + 10.0, -5.0 + 10.0, 60.0 + 10.0, 25.0])
    assert torch.allclose(outputs[5], expected_chunk1, atol=1e-4)


def test_pi05_select_action_anchor_patch_and_factory_integration(monkeypatch):
    register()
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    input_features, output_features, dataset_stats = _b601_features_and_stats(-20.0, 20.0)
    pi05_cfg = PI05Config(
        input_features=input_features,
        output_features=output_features,
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        action_feature_names=list(B601_JOINT_ACTION_NAMES),
        device="cpu",
        chunk_size=10,
        n_action_steps=4,
    )
    pi05_cfg._evo_rlt_state_to_action_scale = list(B601_STATE_TO_ACTION_SCALE)

    # Mock AutoTokenizer only if needed; check factory inserts EvoRLTRelativeActionsProcessorStep on PI05.
    pre, post = make_pre_post_processors(pi05_cfg, pretrained_path=None, dataset_stats=dataset_stats)
    rel = next((s for s in pre.steps if isinstance(s, EvoRLTRelativeActionsProcessorStep)), None)
    abs_s = next((s for s in post.steps if isinstance(s, EvoRLTAbsoluteActionsProcessorStep)), None)
    assert rel is not None and rel.enabled is True
    assert rel.state_to_action_scale == list(B601_STATE_TO_ACTION_SCALE)
    assert abs_s is not None and abs_s.relative_step is rel

    # Lightweight PI05Policy instance testing the patched select_action + reset queue behavior.
    dummy_pi05 = PI05Policy.__new__(PI05Policy)
    torch.nn.Module.__init__(dummy_pi05)
    dummy_pi05.config = pi05_cfg
    dummy_pi05._rtc_enabled = lambda: False
    dummy_pi05.reset()

    def fake_chunk(batch, **_kwargs):
        del batch
        out = torch.zeros((1, 10, 7), dtype=torch.float32)
        out[:, :, :6] = 0.25  # +5.0 raw offset on [-20, 20]
        out[:, :, 6] = -0.2   # 20.0 on [0, 50]
        return out

    monkeypatch.setattr(dummy_pi05, "predict_action_chunk", fake_chunk)

    simple_pre, simple_post, _ = _make_b601_rel_pipeline(-20.0, 20.0)
    acts = []
    for tick in range(5):
        obs = {
            OBS_STATE: torch.tensor([tick * 4.0, 0.0, tick * 4.0, 0.0, 0.0, 0.0, 120.0], dtype=torch.float32)
        }
        acts.append(simple_post(dummy_pi05.select_action(simple_pre(obs))).squeeze(0))

    # Ticks 0..3 anchored at tick 0 -> [5, 5, 5, 5, 5, 5, 20]
    for tick in range(4):
        assert torch.allclose(acts[tick], torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 20.0]), atol=1e-4)
    # Tick 4 starts chunk 1 -> anchored at state[4]=[16, 0, 16] => cmd=[16, 0, -16] + 5 = [21, 5, -11]
    assert torch.allclose(acts[4], torch.tensor([21.0, 5.0, -11.0, 5.0, 5.0, 5.0, 20.0]), atol=1e-4)


def _make_stub_chunk_ac_policy(*, action_dim: int = 7, chunk_length: int = 4, chunk_exec_steps: int = 3):
    from evo_rlt.core.phase_controller import PhaseController

    policy = ChunkACPolicy.__new__(ChunkACPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = ChunkACPolicyConfig(
        chunk_length=chunk_length,
        action_dim=action_dim,
        proprio_dim=action_dim,
        chunk_exec_steps=chunk_exec_steps,
        phase_mode="always_vla",
        device="cpu",
    )
    policy.vla_ref = True
    policy._rtc_config = None
    policy._vla_rtc_config = None
    policy._active_pi05_rtc_config = None
    policy._rtc_action_queue = None
    policy._rtc_latency_tracker = None
    policy._rtc_fps = 30.0
    policy._rtc_action_queue_size_to_get_new_actions = 1
    policy._rtc_worker = None
    policy._rtc_worker_error = None
    policy._rtc_generation = 0
    policy._rtc_active_worker_generation = None
    from threading import Lock
    from collections import deque

    policy._rtc_lock = Lock()
    policy._rtc_inference_lock = Lock()
    policy._rtc_step_metadata = deque()
    policy._rtc_selected_step_metadata = deque()
    policy._last_sync_replay_cache = None
    policy._sync_anchor_ctx = None
    policy._rtc_anchor_ctx = None

    class _FakeVLA:
        def __init__(self):
            self.config = SimpleNamespace(rtc_config=None)
            self.rtc_calls = []
            self.chunk_outputs = []

        def init_rtc_processor(self):
            return None

        def predict_action_chunk(self, _batch, **kwargs):
            self.rtc_calls.append(kwargs)
            return self.chunk_outputs.pop(0)

    fake_vla = _FakeVLA()
    object.__setattr__(
        policy,
        "_rl_token_policy",
        SimpleNamespace(_pi05=fake_vla, rl_token=None, eval=lambda: None),
    )

    class _FakeModifier:
        def __init__(self):
            self.phase_ctrl = PhaseController(mode="manual")
            self.phase_ctrl.trigger_vla()
            self.is_rl_phase = False
            self.queue = deque()
            self._step_metadata = []
            self.last_encoded_replay = None

        @property
        def needs_new_chunk(self):
            return len(self.queue) == 0

        def compute_chunk(self, vla_chunk, _proprio, _prefix):
            for _ in range(chunk_length):
                self._step_metadata.append(SimpleNamespace(phase=0, source_type=0))
            return vla_chunk

        def enqueue(self, chunk):
            for t in range(chunk_exec_steps):
                self.queue.append(chunk[:, t])

        def pop_action(self):
            return self.queue.popleft()

        def reset(self):
            self.queue.clear()
            self._step_metadata.clear()

    policy.modifier = _FakeModifier()
    policy.target_critic = torch.nn.Identity()
    policy._prefix_capture = SimpleNamespace(consume=lambda: torch.zeros(1, 2, 32))
    return policy, fake_vla


def test_chunk_ac_sync_and_rtc_reanchoring():
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    pre, post, _ = _make_b601_rel_pipeline(-20.0, 20.0)
    policy, fake_vla = _make_stub_chunk_ac_policy(action_dim=7, chunk_length=4, chunk_exec_steps=3)

    # 1) Sync mode: chunk output constant norm rel = 0.5 (+10 deg on arms), gripper norm = 0.0 (25.0).
    chunk_c = torch.zeros(1, 4, 7)
    chunk_c[:, :, :6] = 0.5
    fake_vla.chunk_outputs = [chunk_c.clone(), chunk_c.clone()]

    sync_out = []
    for tick in range(4):
        obs = {OBS_STATE: torch.tensor([[tick * 3.0, 0.0, tick * 3.0, 0.0, 0.0, 0.0, 120.0]])}
        sync_out.append(post(policy.select_action(pre(obs))).squeeze(0))

    # Ticks 0, 1, 2 stay anchored to tick 0!
    for tick in range(3):
        assert torch.allclose(sync_out[tick], torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 25.0]), atol=1e-4)
    # Tick 3 starts new chunk -> anchored to tick 3 (q0=9, q2=9 => cmd [9, 0, -9] + 10 = [19, 10, 1]).
    assert torch.allclose(sync_out[3], torch.tensor([19.0, 10.0, 1.0, 10.0, 10.0, 10.0, 25.0]), atol=1e-4)

    # 2) Async RTC mode: verify prev_chunk_left_over re-anchoring between state_0 and state_1.
    policy.reset()
    rtc_cfg = RTCConfig(enabled=True, execution_horizon=4, max_guidance_weight=5.0)
    policy.configure_rtc(rtc_cfg, fps=30.0, action_queue_size_to_get_new_actions=0)
    fake_vla.rtc_calls.clear()

    # Chunk 0 computed at state_0 = [0, 0, 0, 0, 0, 0, 120]: norm 0.5 => world target = +10 on arms, 25 on gripper.
    fake_vla.chunk_outputs = [chunk_c.clone()]
    obs0 = pre({OBS_STATE: torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 120.0]])})
    req0 = policy._prepare_rtc_request(obs0)
    assert len(req0) == 6
    policy._predict_and_merge_rtc_chunk(*req0)

    # Consume 1 action (remaining 3 steps in queue anchored to state_0).
    popped0 = post(policy._select_action_rtc(obs0)).squeeze(0)
    assert torch.allclose(popped0, torch.tensor([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 25.0]), atol=1e-4)
    # Wait/clear any background refill worker so next _prepare_rtc_request runs deterministically.
    policy._wait_for_rtc_worker()

    # Now state advances to state_1 = [4, 0, 8, 0, 0, 0, 180] (cmd anchor = [4, 0, -8, 0, 0, 0, 30]).
    # Previous world targets [+10, +10, +10, ..., 25] expressed relative to state_1 are:
    # delta[0] = 10 - 4 = +6 -> norm = 6 / 20 = +0.30
    # delta[2] = 10 - (-8) = +18 -> norm = 18 / 20 = +0.90
    # dim[6] (gripper) excluded -> stays 25 -> norm 0.0!
    obs1 = pre({OBS_STATE: torch.tensor([[4.0, 0.0, 8.0, 0.0, 0.0, 0.0, 180.0]])})
    fake_vla.chunk_outputs.append(torch.full((1, 4, 7), 0.25))
    req1 = policy._prepare_rtc_request(obs1)
    assert len(req1) == 6
    policy._predict_and_merge_rtc_chunk(*req1)

    reanchored_leftover = fake_vla.rtc_calls[-1]["prev_chunk_left_over"]
    assert reanchored_leftover is not None
    expected_norm = torch.tensor([0.3, 0.5, 0.9, 0.5, 0.5, 0.5, 0.0])
    assert torch.allclose(reanchored_leftover[0], expected_norm, atol=1e-4)

    # After merge, popped action must use state_1's anchor (raw rel = +5 deg on [0.25], dim 6 = 30.0 on [0.25]).
    popped1 = post(policy._select_action_rtc(obs1)).squeeze(0)
    assert torch.allclose(popped1, torch.tensor([9.0, 5.0, -3.0, 5.0, 5.0, 5.0, 31.25]), atol=1e-4)


def test_hil_cfg_and_online_replay_with_wall_relative_actions(tmp_path: Path, monkeypatch):
    register()
    pre, post, _ = _make_b601_rel_pipeline(-20.0, 20.0)

    # 1) HIL CFG test with _evo_rlt_anchor_queue preserved independently for cond/uncond branches.
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    dummy = PI05Policy.__new__(PI05Policy)
    torch.nn.Module.__init__(dummy)
    dummy.config = PI05Config(use_relative_actions=True, device="cpu", chunk_size=4, n_action_steps=3)
    dummy._rtc_enabled = lambda: False
    dummy.reset()

    def cfg_chunk(batch, **_kwargs):
        task_text = batch["task"][0] if isinstance(batch.get("task"), list) else str(batch.get("task"))
        val = 0.4 if "advantage: positive" in task_text.lower() else 0.1
        out = torch.zeros((1, 4, 7), dtype=torch.float32)
        out[:, :, :6] = val  # cond=+8.0 deg, uncond=+2.0 deg
        out[:, :, 6] = 0.0   # 25.0 gripper
        return out

    monkeypatch.setattr(dummy, "predict_action_chunk", cfg_chunk)
    from evo_rlt.adapters.lerobot.record.hil import _capture_policy_runtime_state

    cond_state = _capture_policy_runtime_state(dummy)
    uncond_state = _capture_policy_runtime_state(dummy)
    acp_cfg = ACPInferenceConfig(enable=True, use_cfg=True, cfg_beta=2.0)

    # Run 3 ticks with moving state: CFG = 2.0 + 2.0*(8.0 - 2.0) = +14.0 deg offset from tick 0 anchor!
    cfg_outs = []
    for tick in range(3):
        obs_np = {OBS_STATE: np.array([tick * 5.0, 0.0, tick * 5.0, 0.0, 0.0, 0.0, 120.0], dtype=np.float32)}
        cfg_outs.append(
            _predict_policy_action_with_acp_inference(
                observation_frame=obs_np,
                policy=dummy,
                device=torch.device("cpu"),
                preprocessor=pre,
                postprocessor=post,
                use_amp=False,
                task="Unscrew bulb",
                robot_type=B601_ROBOT_TYPE,
                acp_inference=acp_cfg,
                cond_runtime_state=cond_state,
                uncond_runtime_state=uncond_state,
            ).squeeze(0)
        )
    for tick in range(3):
        assert torch.allclose(cfg_outs[tick], torch.tensor([14.0, 14.0, 14.0, 14.0, 14.0, 14.0, 25.0]), atol=1e-4)

    # 2) RecordingOnlineReplay with full WallOSS05 relative preprocessor (Tokenizer skipped on CPU).
    raw_dir = tmp_path / "raw_wall_replay"
    action_token_id = _build_tiny_qwen_assets(raw_dir)
    raw_vlm = _tiny_raw_vlm_config(action_token_id=action_token_id, vocab_size=128)
    (raw_dir / "config.json").write_text(json.dumps(raw_vlm, indent=2), encoding="utf-8")
    from lerobot.configs.policies import PreTrainedConfig

    raw_cli_cfg = PreTrainedConfig.from_pretrained(raw_dir, cli_overrides=["--use_relative_actions=true"])
    assert isinstance(raw_cli_cfg, WallOSS05Config) and raw_cli_cfg.use_relative_actions is True

    input_features, output_features, dataset_stats = _b601_features_and_stats(-20.0, 20.0)
    wall_cfg = WallOSS05Config(
        pretrained_name_or_path=str(raw_dir),
        dtype="float32",
        vlm_config=adapt_wall_oss_05_raw_config(raw_vlm),
        input_features=input_features,
        output_features=output_features,
        chunk_size=32,
        n_action_steps=32,
        device="cpu",
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        action_feature_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
    )
    wall_cfg.validate_features()
    wall_pre, _ = make_wall_oss_05_pre_post_processors(wall_cfg, dataset_stats=dataset_stats)

    class _ReplayWallPolicy:
        config = SimpleNamespace(device="cpu", use_amp=False, chunk_length=2, action_dim=7, proprio_dim=7)

        def encode_replay_observation(self, batch):
            return batch[OBS_STATE][:, :7].clone(), torch.zeros(1, 2, 7)

    cache_dir = tmp_path / "replay_cache"
    replay = RecordingOnlineReplay(_ReplayWallPolicy(), wall_pre, cache_dir, defer_encoding=False)
    replay.start_episode(0)
    scale = np.asarray(B601_STATE_TO_ACTION_SCALE, dtype=np.float32)
    q0 = np.array([0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 120.0], dtype=np.float32)
    for step in range(3):
        obs = {OBS_STATE: q0 + step * np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)}
        cmd = q0 / scale
        cmd[:6] += 5.0  # +5 deg offset from chunk anchor on dims 0..5 -> norm = 5/20 = 0.25
        cmd[6] = 25.0   # absolute gripper -> norm = 0.0 on [0, 50]
        replay.on_frame(
            observation_frame={**obs, "observation.images.front": np.zeros((28, 28, 3), dtype=np.uint8), "observation.images.side": np.zeros((28, 28, 3), dtype=np.uint8)},
            action=torch.from_numpy(cmd),
            source_type=SOURCE_HUMAN,
            is_critical=1.0,
            task="Unscrew light bulb",
            robot_type=B601_ROBOT_TYPE,
        )
    replay.finish_episode("success")
    ds = ChunkTransitionDataset(cache_dir)
    assert len(ds) == 2
    # Chunk 0 (steps 0 and 1): both steps stay anchored to step 0 state q0 even as step 1 state moves by +1 deg!
    expected_c0 = torch.tensor(
        [[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.0], [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.0]]
    )
    assert torch.allclose(ds[0]["exec_chunk"], expected_c0, atol=1e-4)
    # Chunk 1 (step 2, padded): anchor updates to step 2 state (q0[0]+2=2.0), so delta[0]=5.0-2.0=3.0 => 3/20=0.15.
    assert torch.allclose(
        ds[1]["exec_chunk"][0], torch.tensor([0.15, 0.25, 0.25, 0.25, 0.25, 0.25, 0.0]), atol=1e-4
    )


def test_wall_hub_id_resolution_and_pi05_base_relative_injection(tmp_path: Path, monkeypatch):
    register()
    import huggingface_hub
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    # 1) Wall repo id (`x-square-robot/wall-oss-0.5`) resolves via HF hub cache into WallOSS05Config
    from safetensors.torch import save_file

    wall_snap = tmp_path / "hf_wall_snap"
    action_token_id = _build_tiny_qwen_assets(wall_snap)
    raw_vlm = _tiny_raw_vlm_config(action_token_id=action_token_id, vocab_size=128)
    (wall_snap / "config.json").write_text(json.dumps(raw_vlm, indent=2), encoding="utf-8")
    save_file({"embed_tokens.weight": torch.zeros(128, 32)}, wall_snap / "model.safetensors")

    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo_id, filename, **_kw: str(wall_snap / filename),
    )
    wall_cfg = PreTrainedConfig.from_pretrained(
        "x-square-robot/wall-oss-0.5",
        cli_overrides=["--use_relative_actions=true"],
    )
    assert isinstance(wall_cfg, WallOSS05Config)
    assert wall_cfg.use_relative_actions is True
    assert wall_cfg.pretrained_path == wall_snap

    # 2) PI05 base directory whose saved policy_preprocessor.json omits RelativeActionsProcessorStep
    #    must still receive EvoRLTRelativeActionsProcessorStep + EvoRLTAbsoluteActionsProcessorStep when use_relative_actions=True.
    input_features, output_features, dataset_stats = _b601_features_and_stats(-20.0, 20.0)
    pi05_base_cfg = PI05Config(
        input_features=input_features,
        output_features=output_features,
        use_relative_actions=False,
        device="cpu",
    )
    base_pre, base_post = make_pre_post_processors(pi05_base_cfg, pretrained_path=None, dataset_stats=dataset_stats)
    # Strip any Relative/Absolute steps to mimic upstream lerobot/pi05_base processor JSONs
    base_pre.steps = [s for s in base_pre.steps if not isinstance(s, RelativeActionsProcessorStep)]
    base_post.steps = [s for s in base_post.steps if not isinstance(s, AbsoluteActionsProcessorStep)]
    pi05_base_dir = tmp_path / "pi05_base"
    pi05_base_dir.mkdir(parents=True, exist_ok=True)
    pi05_base_cfg.save_pretrained(pi05_base_dir)
    base_pre.save_pretrained(pi05_base_dir)
    base_post.save_pretrained(pi05_base_dir)

    pi05_rel_cfg = PreTrainedConfig.from_pretrained(
        pi05_base_dir,
        cli_overrides=["--use_relative_actions=true"],
    )
    pi05_rel_cfg._evo_rlt_state_to_action_scale = list(B601_STATE_TO_ACTION_SCALE)
    rel_pre, rel_post = make_pre_post_processors(
        pi05_rel_cfg,
        pretrained_path=pi05_base_dir,
        dataset_stats=dataset_stats,
    )
    rel_idx = next(i for i, s in enumerate(rel_pre.steps) if isinstance(s, EvoRLTRelativeActionsProcessorStep))
    norm_idx = next(i for i, s in enumerate(rel_pre.steps) if isinstance(s, NormalizerProcessorStep))
    abs_idx = next(i for i, s in enumerate(rel_post.steps) if isinstance(s, EvoRLTAbsoluteActionsProcessorStep))
    unnorm_idx = next(i for i, s in enumerate(rel_post.steps) if isinstance(s, UnnormalizerProcessorStep))
    assert rel_idx < norm_idx
    assert abs_idx > unnorm_idx
    assert rel_pre.steps[rel_idx].enabled is True
    assert rel_pre.steps[rel_idx].state_to_action_scale == list(B601_STATE_TO_ACTION_SCALE)
    assert rel_post.steps[abs_idx].relative_step is rel_pre.steps[rel_idx]

    # 3) Upstream lerobot/pi05_base Hub snapshot uses `"relative_actions_processor"` in JSON,
    #    whereas LeRobot 0.5.1 registered `"delta_actions_processor"`. Verify alias & upgrade work.
    from lerobot.processor import ProcessorStepRegistry

    assert ProcessorStepRegistry.get("relative_actions_processor") is RelativeActionsProcessorStep
    full_pre, full_post = make_pre_post_processors(pi05_base_cfg, pretrained_path=None, dataset_stats=dataset_stats)
    pi05_hub_dir = tmp_path / "pi05_hub_alias"
    pi05_hub_dir.mkdir(parents=True, exist_ok=True)
    pi05_base_cfg.save_pretrained(pi05_hub_dir)
    full_pre.save_pretrained(pi05_hub_dir)
    full_post.save_pretrained(pi05_hub_dir)
    pre_json_path = pi05_hub_dir / "policy_preprocessor.json"
    pre_payload = json.loads(pre_json_path.read_text(encoding="utf-8"))
    for step_cfg in pre_payload["steps"]:
        if step_cfg.get("registry_name") == "delta_actions_processor":
            step_cfg["registry_name"] = "relative_actions_processor"
    pre_json_path.write_text(json.dumps(pre_payload, indent=2), encoding="utf-8")

    hub_pre, hub_post = make_pre_post_processors(
        pi05_rel_cfg,
        pretrained_path=pi05_hub_dir,
        dataset_stats=dataset_stats,
    )
    hub_rel = next(s for s in hub_pre.steps if isinstance(s, EvoRLTRelativeActionsProcessorStep))
    hub_abs = next(s for s in hub_post.steps if isinstance(s, EvoRLTAbsoluteActionsProcessorStep))
    assert not any(
        type(s) is RelativeActionsProcessorStep for s in hub_pre.steps
    )
    assert hub_rel.enabled is True
    assert hub_rel.state_to_action_scale == list(B601_STATE_TO_ACTION_SCALE)
    assert hub_abs.relative_step is hub_rel


def test_b601_safe_cli_home_subcommand_connects_and_safe_disconnects(monkeypatch):
    import importlib.util
    import sys
    from unittest.mock import Mock
    import lerobot.robots as robots_mod

    cli_path = Path(__file__).resolve().parents[2] / "scripts" / "b601_safe_cli.py"
    spec = importlib.util.spec_from_file_location("b601_safe_cli_home_test", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = cli_mod
    spec.loader.exec_module(cli_mod)

    assert cli_mod.run_cli(["home", "--help"]) == 0

    events: list[str] = []

    class _FakeBus:
        def disable_all(self):
            events.append("bus.disable_all")

        def poll_feedback_once(self):
            pass

        def close_bus(self):
            events.append("bus.close_bus")

        def close(self):
            events.append("bus.close")

    class _FakeMotor:
        def __init__(self, name: str, idx: int):
            self.name = name
            self.idx = idx
            self.mode = 2

        def disable(self):
            events.append(f"disable:{self.name}")
            self.mode = 0

        def request_feedback(self):
            pass

        def get_state(self):
            return SimpleNamespace(arbitration_id=(2 << 24) | ((self.mode & 0x3) << 22) | ((self.idx & 0xFF) << 8) | 0xFD)

        def clear_error(self):
            pass

        def close(self):
            pass

    motors = {n: _FakeMotor(n, i + 1) for i, n in enumerate(B601_JOINT_ACTION_NAMES)}
    fake_robot = SimpleNamespace(
        config=SimpleNamespace(disable_torque_on_disconnect=True),
        calibration={"shoulder_pan": object()},
        motor_type="rs",
        motors=motors,
        bus=None,
        cameras={},
        _in_safe_zero=False,
        _emergency_disable_requested=False,
        _skip_safe_zero_on_disconnect=False,
        safe_zero=Mock(side_effect=lambda **_kw: events.append("safe_zero")),
        connect=Mock(side_effect=lambda calibrate=True: (events.append(f"connect:{calibrate}"), setattr(fake_robot, "bus", _FakeBus()))),
    )

    monkeypatch.setattr(robots_mod, "make_robot_from_config", lambda cfg: fake_robot)
    rc = cli_mod.run_cli(
        [
            "home",
            "--robot.type=seeed_b601_rs_follower",
            "--robot.port=can0",
            "--robot.id=follower1",
            "--robot.can_adapter=socketcan",
        ]
    )
    assert rc == 0
    assert events[0] == "connect:False"
    assert "safe_zero" in events
    assert fake_robot.bus is None
    assert all(m.mode == 0 for m in motors.values())
