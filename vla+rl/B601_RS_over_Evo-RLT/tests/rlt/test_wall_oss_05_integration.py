from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file as save_safetensors_file


def _build_tiny_qwen_assets(asset_dir: Path) -> int:
    """Create a minimal offline Qwen2.5-VL tokenizer + image processor dir in tmp_path."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import AddedToken, Qwen2_5_VLProcessor, Qwen2TokenizerFast, Qwen2VLImageProcessor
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
        "system",
        "user",
        "assistant",
        "You",
        "are",
        "a",
        "helpful",
        "assistant.",
        "Observation:",
        "front",
        "view:",
        "right",
        "wrist",
        "face",
        "view",
        "Instruction:",
        "Predict",
        "the",
        "next",
        "action",
        "in",
        "robot",
        "action.",
        "Proprioception:",
        "Unscrew",
        "light",
        "bulb",
    ]
    next_id = len(vocab)
    for w in words:
        if w not in vocab:
            vocab[w] = next_id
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
    # _load_qwen_processor adds <|propri|> then <|action|> starting at index 64 -> action_token_id=65.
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


def _b601_features_and_stats(height: int = 28, width: int = 28):
    from lerobot.configs.types import FeatureType, PolicyFeature

    input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
        "observation.images.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width)),
        "observation.images.side": PolicyFeature(type=FeatureType.VISUAL, shape=(3, height, width)),
    }
    output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    dataset_stats = {
        "observation.state": {
            "q01": torch.full((7,), -1.0),
            "q99": torch.full((7,), 1.0),
            "min": torch.full((7,), -1.0),
            "max": torch.full((7,), 1.0),
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        "action": {
            "q01": torch.full((7,), -1.0),
            "q99": torch.full((7,), 1.0),
            "min": torch.full((7,), -1.0),
            "max": torch.full((7,), 1.0),
            "mean": torch.zeros(7),
            "std": torch.ones(7),
        },
        "observation.images.front": {
            "mean": torch.zeros(3, 1, 1),
            "std": torch.ones(3, 1, 1),
        },
        "observation.images.side": {
            "mean": torch.zeros(3, 1, 1),
            "std": torch.ones(3, 1, 1),
        },
    }
    return input_features, output_features, dataset_stats


def _make_tiny_saved_wall_checkpoint(tmp_path: Path):
    """Build both a raw author snapshot dir and a saved LeRobot wall_oss_05 SFT dir."""
    from evo_rlt.adapters.lerobot import register
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
        B601_CAMERA_KEY_MAPPING,
        WallOSS05Config,
        adapt_wall_oss_05_raw_config,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
        make_wall_oss_05_pre_post_processors,
    )

    register()
    raw_dir = tmp_path / "raw_wall_oss_05"
    action_token_id = _build_tiny_qwen_assets(raw_dir)
    raw_vlm = _tiny_raw_vlm_config(action_token_id=action_token_id, vocab_size=128)
    (raw_dir / "config.json").write_text(json.dumps(raw_vlm, indent=2), encoding="utf-8")

    input_features, output_features, dataset_stats = _b601_features_and_stats()
    cfg = WallOSS05Config(
        pretrained_name_or_path=str(raw_dir),
        dtype="float32",
        vlm_config=adapt_wall_oss_05_raw_config(raw_vlm),
        input_features=input_features,
        output_features=output_features,
        chunk_size=32,
        n_action_steps=32,
        device="cpu",
    )
    policy = WallOSS05Policy(cfg)
    assert cfg.camera_key_mapping == B601_CAMERA_KEY_MAPPING

    # Write a raw author model.safetensors (unprefixed + dummy normalizer_* buffers).
    raw_tensors = {
        key.removeprefix("model."): val.detach().clone().contiguous()
        for key, val in policy.state_dict().items()
        if key != "model.lm_head.weight"
    }
    raw_tensors["model.normalizer_state.min"] = torch.zeros(7)
    raw_tensors["action_preprocessor.normalizer_action.delta"] = torch.ones(7)
    save_safetensors_file(raw_tensors, str(raw_dir / "model.safetensors"))

    # Save canonical LeRobot SFT directory including processors + bundled tokenizer assets.
    saved_dir = tmp_path / "saved_wall_oss_05"
    pre, post = make_wall_oss_05_pre_post_processors(cfg, dataset_stats=dataset_stats)
    policy.save_pretrained(saved_dir)
    pre.save_pretrained(saved_dir)
    post.save_pretrained(saved_dir)
    return raw_dir, saved_dir, cfg, policy, pre, post, dataset_stats


def test_wall_oss_05_registry_config_and_dual_loading(tmp_path):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    from evo_rlt.adapters.lerobot import register
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
        B601_CAMERA_KEY_MAPPING,
        WallOSS05Config,
        adapt_wall_oss_05_raw_config,
        load_wall_oss_05_config_from_dir,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy

    register()
    assert PreTrainedConfig._choice_registry["wall_oss_05"] is WallOSS05Config
    assert get_policy_class("wall_oss_05") is WallOSS05Policy

    raw_dir, saved_dir, cfg, orig_policy, _pre, _post, _stats = _make_tiny_saved_wall_checkpoint(tmp_path)

    # 1. Config draccus round-trip & bundled tokenizer assets on _save_pretrained
    for fname in ("config.json", "model.safetensors", "tokenizer.json"):
        assert (saved_dir / fname).is_file(), f"Missing bundled asset {fname}"
    assert (saved_dir / "preprocessor_config.json").is_file() or (saved_dir / "processor_config.json").is_file()
    loaded_cfg = load_wall_oss_05_config_from_dir(saved_dir)
    assert isinstance(loaded_cfg, WallOSS05Config)
    assert loaded_cfg.camera_key_mapping == B601_CAMERA_KEY_MAPPING
    assert loaded_cfg.vlm_config is not None

    # 2. Raw author dir config & policy loading (verifies normalizer_* exclusion + B601 feature resolution)
    raw_defaults = adapt_wall_oss_05_raw_config(
        {k: v for k, v in _tiny_raw_vlm_config().items() if k not in ("action_token_id", "pad_token_id")}
    )
    assert raw_defaults["action_token_id"] == 151666
    assert raw_defaults["pad_token_id"] == 0

    raw_loaded_cfg = PreTrainedConfig.from_pretrained(raw_dir)
    assert isinstance(raw_loaded_cfg, WallOSS05Config)
    assert raw_loaded_cfg.vlm_config["vocab_size"] == 128
    assert raw_loaded_cfg.vlm_config["action_token_id"] == 65

    raw_loaded_cfg.input_features = cfg.input_features
    raw_loaded_cfg.output_features = cfg.output_features
    raw_loaded_cfg.dtype = "float32"
    raw_loaded_cfg.device = "cpu"
    raw_policy = WallOSS05Policy.from_pretrained(raw_dir, config=raw_loaded_cfg)
    assert torch.allclose(
        raw_policy.model.model.embed_tokens.weight,
        orig_policy.model.model.embed_tokens.weight,
    )

    # 3. Native saved LeRobot reload + make_pre_post_processors via registered factory
    native_policy = WallOSS05Policy.from_pretrained(saved_dir)
    assert torch.allclose(
        native_policy.model.model.embed_tokens.weight,
        orig_policy.model.model.embed_tokens.weight,
    )
    loaded_pre, loaded_post = make_pre_post_processors(native_policy.config, pretrained_path=saved_dir)
    sample = {
        "observation.state": torch.linspace(-0.5, 0.5, 7),
        "observation.images.front": torch.rand(3, 28, 28),
        "observation.images.side": torch.rand(3, 28, 28),
        "task": "Unscrew light bulb",
        "action": torch.linspace(-0.25, 0.25, 7).view(1, 1, 7).expand(1, 32, 7).clone(),
    }
    batch = loaded_pre(sample)
    assert batch["input_ids"].shape[0] == 1
    assert torch.all(batch["input_ids"][0, -32:] == 65)
    assert batch["dof_mask"].shape == (1, 32, 26)
    assert bool(batch["dof_mask"][0, 0, :7].all())
    assert not bool(batch["dof_mask"][0, 0, 7:].any())

    cropped = loaded_post(torch.zeros(1, 32, 26))
    assert cropped.shape == (1, 32, 7)


def test_wall_oss_05_forward_rtc_and_microbatch_slicing(tmp_path):
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from evo_rlt.cli.train_vla import update_policy_microbatched

    _raw_dir, _saved_dir, cfg, policy, pre, post, _stats = _make_tiny_saved_wall_checkpoint(tmp_path)

    # Forward reduction="mean" & "none" and predict_action_chunk with RTC
    batch = pre(
        {
            "observation.state": torch.tensor([[0.1] * 7, [0.2] * 7, [0.3] * 7], dtype=torch.float32),
            "observation.images.front": torch.rand(3, 3, 28, 28),
            "observation.images.side": torch.rand(3, 3, 28, 28),
            "task": ["Unscrew light bulb"] * 3,
            "action": torch.stack(
                [torch.full((32, 7), 0.05 * (i + 1)) for i in range(3)],
                dim=0,
            ),
        }
    )

    mean_loss, info = policy.forward(batch, reduction="mean")
    assert mean_loss.ndim == 0 and torch.isfinite(mean_loss)
    assert "flow_loss" in info

    none_loss, _ = policy.forward(batch, reduction="none")
    assert none_loss.shape == (3,)
    assert torch.isfinite(none_loss).all()

    policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=8, max_guidance_weight=5.0)
    policy.init_rtc_processor()
    n_p0 = int(batch["image_grid_thw"][:2].prod(dim=-1).sum().item())
    single_batch = {
        "input_ids": batch["input_ids"][:1],
        "attention_mask": batch["attention_mask"][:1],
        "moe_token_types": batch["moe_token_types"][:1],
        "dof_mask": batch["dof_mask"][:1],
        "observation.state": batch["observation.state"][:1],
        "pixel_values": batch["pixel_values"][:n_p0],
        "image_grid_thw": batch["image_grid_thw"][:2],
    }
    chunk = policy.predict_action_chunk(
        single_batch,
        inference_delay=2,
        prev_chunk_left_over=torch.zeros(1, 32, 26),
        execution_horizon=8,
    )
    assert chunk.shape == (1, 32, 26)
    assert post(chunk).shape == (1, 32, 7)

    # Microbatch slicing parity with packed pixel_values + image_grid_thw
    class _DummyAcc:
        gradient_accumulation_steps = 1

        def no_sync(self, _model):
            from contextlib import nullcontext
            return nullcontext()

        def autocast(self):
            from contextlib import nullcontext
            return nullcontext()

        def backward(self, loss):
            loss.backward()

        def clip_grad_norm_(self, params, max_norm):
            return torch.nn.utils.clip_grad_norm_(params, max_norm)

        def unwrap_model(self, model, keep_fp32_wrapper=True):
            del keep_fp32_wrapper
            return model

    class _DummyMetrics:
        def __init__(self):
            self.loss = 0.0
            self.grad_norm = 0.0
            self.lr = 0.0
            self.update_s = 0.0

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)
    metrics = _DummyMetrics()
    update_policy_microbatched(
        metrics,
        policy,
        batch,
        opt,
        grad_clip_norm=1.0,
        accelerator=_DummyAcc(),
        microbatch_size=2,
    )
    assert metrics.loss > 0.0


def test_wall_oss_05_rlt_token_ac_processors_and_rebot_plan(tmp_path, monkeypatch):
    import evo_rlt.adapters.lerobot.rebot.access as rebot_access
    import evo_rlt.cli.rebot_plan as rebot_plan_mod
    from evo_rlt.adapters.lerobot.policies.action_modifier import PrefixOutputCapture
    from evo_rlt.adapters.lerobot.policies.configuration_rlt_ac import ChunkACPolicyConfig
    from evo_rlt.adapters.lerobot.policies.configuration_rlt_token import RLTokenPolicyConfig
    from evo_rlt.adapters.lerobot.policies.modeling_rlt_ac import ChunkACPolicy
    from evo_rlt.adapters.lerobot.policies.modeling_rlt_token import RLTokenPolicy
    from evo_rlt.adapters.lerobot.policies.processor_rlt_ac import make_rlt_ac_pre_post_processors
    from evo_rlt.adapters.lerobot.policies.processor_rlt_common import load_sft_vla_processors
    from evo_rlt.adapters.lerobot.policies.processor_rlt_token import make_rlt_token_pre_post_processors
    from evo_rlt.adapters.lerobot.policies.vla_backbone import postprocess_vla_prefix_tokens
    from evo_rlt.cli.rebot_plan import recording_plan
    from evo_rlt.cli.rebot_policy_trial import main as _unused  # noqa: F401

    raw_dir, saved_dir, _cfg, _wall_policy, _pre, _post, _stats = _make_tiny_saved_wall_checkpoint(tmp_path)

    # load_sft_vla_processors handles both saved LeRobot dir & raw dir without policy_preprocessor.json
    pre_saved, post_saved = load_sft_vla_processors(
        str(saved_dir), tokenizer_path="google/paligemma-3b-pt-224", device="cpu"
    )
    pre_raw, _post_raw = load_sft_vla_processors(str(raw_dir), vla_type="wall_oss_05", device="cpu")
    sample = {
        "observation.state": torch.zeros(7),
        "observation.images.front": torch.rand(3, 28, 28),
        "observation.images.side": torch.rand(3, 28, 28),
        "task": "Unscrew light bulb",
        "action": torch.zeros(1, 32, 7),
    }
    batch_saved = pre_saved(sample)
    batch_raw = pre_raw(sample)
    assert batch_saved["input_ids"].shape == batch_raw["input_ids"].shape
    assert post_saved(torch.zeros(1, 32, 26)).shape == (1, 32, 7)

    # RLTokenPolicy training + teacher-forced vs PrefixOutputCapture parity
    rlt_cfg = RLTokenPolicyConfig(
        vla_pretrained_path=str(saved_dir),
        vla_type=None,
        vla_dtype="float32",
        device="cpu",
        token_pool_size=0,
        image_only=True,
        camera_keys=["front", "side"],
        image_resolution=(28, 28),
        rl_token_dim=32,
        rl_token_nhead=4,
        rl_token_enc_layers=1,
        rl_token_dec_layers=1,
        rl_token_ff_dim=64,
        action_dim=7,
        proprio_dim=7,
    )
    tok_pre, tok_post = make_rlt_token_pre_post_processors(rlt_cfg)
    assert tok_post(torch.zeros(1, 32, 26)).shape == (1, 32, 7)
    tok_batch = tok_pre(sample)

    rlt_policy = RLTokenPolicy(rlt_cfg)
    loss_rlt, info_rlt = rlt_policy.forward(tok_batch)
    assert torch.isfinite(loss_rlt) and "loss_recon" in info_rlt

    torch.manual_seed(0)
    with torch.no_grad():
        _, _, tf_prefix = rlt_policy._forward_pi05_with_prefix(tok_batch, reduction="mean")
        tf_visual = postprocess_vla_prefix_tokens(
            rlt_policy._pi05,
            tf_prefix,
            image_only=True,
            num_image_tokens=0,
            pool_size=0,
        )
        cam0_visual = postprocess_vla_prefix_tokens(
            rlt_policy._pi05,
            tf_prefix,
            image_only=True,
            num_image_tokens=0,
            pool_size=0,
            active_camera_indices=[0],
        )
    assert tf_visual.shape[1] > cam0_visual.shape[1]

    cap = PrefixOutputCapture(token_pool_size=0, image_only=True)
    cap.attach(rlt_policy._pi05)
    try:
        rlt_policy._pi05.predict_action_chunk(tok_batch)
        deploy_visual = cap.consume()
    finally:
        cap.detach()
    assert deploy_visual.shape == tf_visual.shape
    assert torch.allclose(deploy_visual, tf_visual, atol=1e-4, rtol=1e-4)

    rlt_save_dir = tmp_path / "rlt_token_ckpt"
    rlt_policy.save_pretrained(rlt_save_dir)
    tok_pre.save_pretrained(rlt_save_dir)
    tok_post.save_pretrained(rlt_save_dir)

    # ChunkACPolicy forward + deploy on Wall-OSS-0.5
    ac_cfg = ChunkACPolicyConfig(
        vla_pretrained_path=str(saved_dir),
        vla_type="wall_oss_05",
        vla_dtype="float32",
        device="cpu",
        rl_token_pretrained_path=str(rlt_save_dir),
        rl_token_dim=32,
        token_pool_size=0,
        image_only=True,
        chunk_length=8,
        action_dim=7,
        proprio_dim=7,
        camera_keys=["front", "side"],
        image_resolution=(28, 28),
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        phase_mode="always_rl",
    )
    ac_pre, ac_post = make_rlt_ac_pre_post_processors(ac_cfg)
    assert ac_post(torch.zeros(1, 32, 26)).shape == (1, 32, 7)
    ac_policy = ChunkACPolicy(ac_cfg)
    ac_batch = {
        "state_vec": torch.randn(2, 39),
        "exec_chunk": torch.randn(2, 8, 7),
        "ref_chunk": torch.randn(2, 8, 7),
        "reward_seq": torch.zeros(2, 8),
        "next_state_vec": torch.randn(2, 39),
        "next_ref_chunk": torch.randn(2, 8, 7),
        "done": torch.zeros(2),
        "actual_steps": torch.full((2,), 8, dtype=torch.long),
    }
    assert ac_pre(ac_batch) is ac_batch
    ac_loss, ac_info = ac_policy.forward(ac_batch)
    assert torch.isfinite(ac_loss) and "loss_critic" in ac_info

    ac_policy.reset()
    deploy_obs = ac_pre({k: v for k, v in sample.items() if k != "action"})
    act_rl = ac_policy.select_action(deploy_obs)
    assert act_rl.shape == (1, 7)
    assert ac_post(act_rl).shape == (1, 7)

    # Dual-CAN rebot_plan recognizes wall_oss_05 and rlt_ac+wall_oss_05 with zero hardware calls
    plan_root = tmp_path / "repo_root"
    cal_dir = plan_root / "configs" / "rebot" / "cal"
    cal_dir.mkdir(parents=True, exist_ok=True)
    setup_path = plan_root / "configs" / "rebot" / "b601_dual_can.json"
    setup_path.write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "alias": "follower",
                        "type": "rebot_follower",
                        "port": "can0",
                        "can_adapter": "socketcan",
                        "id": "b601_follower",
                        "calibration_dir": "cal",
                    },
                    {
                        "alias": "leader",
                        "type": "rebot_leader",
                        "port": "can1",
                        "can_adapter": "socketcan",
                        "id": "b601_leader",
                        "calibration_dir": "cal",
                    },
                ],
                "cameras": [{"alias": "front"}, {"alias": "side"}],
            }
        ),
        encoding="utf-8",
    )

    def _fake_registration(role, root=None):
        return {
            "interface": "can0" if role == "follower" else "can1",
            "robot_id": f"b601_{role}",
            "calibration": cal_dir / f"{role}.json",
        }

    class _FakeFrame:
        reference_sha256 = "0" * 64

        def summary(self):
            return {"mode": "test"}

    monkeypatch.setattr(rebot_plan_mod, "registration", _fake_registration)
    monkeypatch.setattr(rebot_plan_mod, "load_policy_frame", lambda _root: _FakeFrame())
    monkeypatch.setattr(rebot_access, "execution_status", lambda: {"inhibited": False})

    ac_ckpt_dir = tmp_path / "ac_ckpt"
    ac_policy.save_pretrained(ac_ckpt_dir)
    plan_args = SimpleNamespace(
        policy_path=str(saved_dir),
        vla_path=None,
        rl_token_path=None,
        setup_json=str(setup_path),
        dataset_root=str(tmp_path / "ds"),
        repo_id="local/wall_test",
        task="Unscrew light bulb",
        episodes=1,
        seconds=5,
        reset_seconds=5,
        online_replay=False,
        only_critical=False,
        start_with_teleop=False,
        policy_sync_leader=True,
        rtc=False,
        vla_ref=True,
        encoder_output_norm=False,
        zero_reference_sha256=None,
        manual_profile=None,
        phase_mode="always_vla",
    )
    plan_sft = recording_plan(plan_args, plan_root)
    assert plan_sft["configuration_valid"] is True
    assert plan_sft["policy_type"] == "wall_oss_05"
    assert plan_sft["vla_type"] == "wall_oss_05"

    plan_args_rlt = SimpleNamespace(
        **{
            **vars(plan_args),
            "policy_path": str(ac_ckpt_dir),
            "vla_path": str(saved_dir),
            "rl_token_path": str(rlt_save_dir),
            "phase_mode": "always_rl",
        }
    )
    plan_rlt = recording_plan(plan_args_rlt, plan_root)
    assert plan_rlt["policy_type"] == "rlt_ac"
    assert plan_rlt["vla_type"] == "wall_oss_05"
def test_wall_oss_05_select_action_rtc_with_b601_relative_reanchoring(tmp_path, monkeypatch):
    import threading

    from lerobot.configs.types import RTCAttentionSchedule
    from lerobot.policies.factory import make_pre_post_processors

    from evo_rlt.adapters.lerobot.policies.relative_action_processor import (
        B601_JOINT_ACTION_NAMES,
        B601_STATE_TO_ACTION_SCALE,
        EVO_RLT_ANCHOR_CTX_KEY,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
        WallOSS05Config,
        adapt_wall_oss_05_raw_config,
        load_wall_oss_05_config_from_dir,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
        make_wall_oss_05_pre_post_processors,
    )

    raw_dir, _saved_dir, base_cfg, base_policy, _pre, _post, stats = _make_tiny_saved_wall_checkpoint(tmp_path)
    rel_dir = tmp_path / "saved_wall_oss_05_rel"
    rel_cfg = WallOSS05Config(
        pretrained_name_or_path=str(raw_dir),
        dtype="float32",
        vlm_config=adapt_wall_oss_05_raw_config(json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))),
        input_features=base_cfg.input_features,
        output_features=base_cfg.output_features,
        chunk_size=32,
        n_action_steps=32,
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        action_feature_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
        device="cpu",
    )
    rel_policy = WallOSS05Policy(rel_cfg)
    rel_policy.load_state_dict(base_policy.state_dict(), strict=True)
    rel_pre, rel_post = make_wall_oss_05_pre_post_processors(rel_cfg, dataset_stats=stats)
    rel_policy.save_pretrained(rel_dir)
    rel_pre.save_pretrained(rel_dir)
    rel_post.save_pretrained(rel_dir)

    assert json.loads((rel_dir / "config.json").read_text(encoding="utf-8")).get("rtc_config") is None
    rtc_cfg = load_wall_oss_05_config_from_dir(
        rel_dir,
        cli_overrides=[
            "--rtc_config.enabled=true",
            "--rtc_config.execution_horizon=6",
            "--rtc_config.max_guidance_weight=5.0",
            "--rtc_config.prefix_attention_schedule=EXP",
            "--rtc_fps=30.0",
            "--rtc_action_queue_size_to_get_new_actions=28",
            "--rtc_latency_budget_s=0.0",
            "--rtc_guard_s=0.0",
        ],
    )
    assert rtc_cfg.rtc_config is not None
    assert rtc_cfg.rtc_config.enabled is True
    assert rtc_cfg.rtc_config.execution_horizon == 6
    assert rtc_cfg.rtc_config.max_guidance_weight == pytest.approx(5.0)
    assert rtc_cfg.rtc_config.prefix_attention_schedule is RTCAttentionSchedule.EXP
    assert rtc_cfg.rtc_action_queue_size_to_get_new_actions == 28

    policy = WallOSS05Policy.from_pretrained(rel_dir, config=rtc_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(rtc_cfg, pretrained_path=rel_dir)

    assert all(p.requires_grad for p in policy.parameters())

    s_0 = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5, -0.1, 0.8], dtype=torch.float32)
    s_1 = torch.tensor([0.4, 0.1, -0.3, 0.2, -0.1, 0.3, 0.2], dtype=torch.float32)
    img_front = torch.zeros(3, 28, 28, dtype=torch.float32)
    img_side = torch.zeros(3, 28, 28, dtype=torch.float32)

    orig_predict_chunk = policy.predict_action_chunk
    recorded_calls: list[dict] = []
    worker1_started = threading.Event()
    allow_worker1_finish = threading.Event()
    worker1_merged = threading.Event()
    orig_merge = policy._rtc_action_queue.merge

    def wrapped_merge(original_actions, processed_actions, real_delay, action_index_before_inference=None):
        orig_merge(original_actions, processed_actions, real_delay, action_index_before_inference)
        if len(recorded_calls) >= 2:
            worker1_merged.set()

    monkeypatch.setattr(policy._rtc_action_queue, "merge", wrapped_merge)

    def wrapped_predict_chunk(batch, *, noise=None, **kwargs):
        call_idx = len(recorded_calls)
        prev_left = kwargs.get("prev_chunk_left_over")
        recorded_calls.append(
            {
                "call_idx": call_idx,
                "prev_left": None if prev_left is None else prev_left.detach().clone(),
                "inference_delay": kwargs.get("inference_delay"),
                "execution_horizon": kwargs.get("execution_horizon"),
                "chunk_anchor_state": batch[EVO_RLT_ANCHOR_CTX_KEY].raw_state.detach().clone(),
            }
        )
        out = orig_predict_chunk(batch, noise=noise, **kwargs)
        recorded_calls[-1]["out"] = out.detach().clone()
        if call_idx == 1:
            worker1_started.set()
            assert allow_worker1_finish.wait(timeout=5.0)
        return out

    monkeypatch.setattr(policy, "predict_action_chunk", wrapped_predict_chunk)

    with torch.inference_mode():
        # Tick 0: synchronous Chunk 0 anchored at s_0 (qsize 32 -> 31)
        b0 = pre({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a0 = post(policy.select_action(b0, noise=torch.zeros(1, 32, 26)))
        assert a0.shape == (1, 7) and torch.isfinite(a0).all()
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["prev_left"] is None

        # Ticks 1..3 drain queue from 31 -> 28
        for _ in range(3):
            bk = pre({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
            _ = post(policy.select_action(bk))

        # Tick 4 (qsize==28 <= 28): starts background Worker 1 with s_1, while Tick 4 itself pops Chunk 0[4] anchored at s_0
        rel_step = b0[EVO_RLT_ANCHOR_CTX_KEY].step
        rel_step.set_post_anchor(s_0)
        expected_a4_s0 = post(recorded_calls[0]["out"][0, 4:5].clone())
        b4 = pre({"observation.state": s_1, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a4 = post(policy.select_action(b4, noise=torch.zeros(1, 32, 26)))
        assert torch.allclose(a4, expected_a4_s0, atol=1e-5)

        assert worker1_started.wait(timeout=5.0)

        # Ticks 5 and 6 happen BEFORE Worker 1 finishes -> still unanchored at s_0, NOT s_1!
        rel_step.set_post_anchor(s_0)
        expected_a5_s0 = post(recorded_calls[0]["out"][0, 5:6].clone())
        b5 = pre({"observation.state": s_1, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a5 = post(policy.select_action(b5))
        assert torch.allclose(a5, expected_a5_s0, atol=1e-5)

        b6 = pre({"observation.state": s_1, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a6 = post(policy.select_action(b6))
        rel_step.set_post_anchor(s_0)
        assert torch.allclose(a6, post(recorded_calls[0]["out"][0, 6:7].clone()), atol=1e-5)

        # Release Worker 1 after >=3 control ticks (at 30 Hz) and 3 consumed steps (ticks 4, 5, 6)
        import time

        time.sleep(0.11)
        allow_worker1_finish.set()
        assert worker1_merged.wait(timeout=5.0)
        policy._join_finished_rtc_worker()

        # Verify prev_chunk_left_over passed into Chunk 1 was re-anchored from s_0 -> s_1!
        assert len(recorded_calls) == 2
        raw_leftover = recorded_calls[0]["out"][0, 4:].clone()
        expected_reanchored = rel_step.reanchor_normalized_actions(raw_leftover, s_0, s_1)
        assert recorded_calls[1]["prev_left"] is not None
        assert recorded_calls[1]["prev_left"].shape == (28, 26)
        assert torch.allclose(recorded_calls[1]["prev_left"], expected_reanchored, atol=1e-5)
        assert recorded_calls[1]["execution_horizon"] == 6

        # Tick 7 executes Chunk 1[3] unanchored with Chunk 1's own s_1 anchor
        b7 = pre({"observation.state": s_1, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a7 = post(policy.select_action(b7))
        rel_step.set_post_anchor(s_1)
        assert torch.allclose(a7, post(recorded_calls[1]["out"][0, 3:4].clone()), atol=1e-5)

        # Verify large anchor shifts do not clip normalized leftover trajectories to [-1, 1]
        s_big = torch.tensor([5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 0.5], dtype=torch.float32)
        unclipped_reanchored = rel_step.reanchor_normalized_actions(raw_leftover, s_0, s_big)
        assert unclipped_reanchored[:, :6].abs().max() > 1.0
        rel_step.set_post_anchor(s_0)
        expected_phys = post(raw_leftover.clone())
        rel_step.set_post_anchor(s_big)
        actual_phys = post(unclipped_reanchored.clone())
        assert torch.allclose(actual_phys, expected_phys, atol=1e-5)

    assert all(p.requires_grad for p in policy.parameters())
    policy.reset()
    assert policy._rtc_action_queue is not None and policy._rtc_action_queue.qsize() == 0


def test_wall_oss_05_rtc_virtual_padding_dof_mask_and_hold_starvation(tmp_path, monkeypatch):
    import threading
    import time

    from lerobot.configs.types import RTCAttentionSchedule
    from lerobot.policies.factory import make_pre_post_processors

    from evo_rlt.adapters.lerobot.policies.relative_action_processor import (
        B601_JOINT_ACTION_NAMES,
        B601_STATE_TO_ACTION_SCALE,
        EVO_RLT_ANCHOR_CTX_KEY,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
        WallOSS05Config,
        adapt_wall_oss_05_raw_config,
        load_wall_oss_05_config_from_dir,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
        WALL_OSS_LAZY_TOKENIZER,
        WallOSS05TokenizerStep,
        make_wall_oss_05_pre_post_processors,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.rtc_wall_oss_05 import (
        build_model_space_rtc_condition,
    )

    raw_dir, _saved_dir, base_cfg, base_policy, _pre, _post, stats = _make_tiny_saved_wall_checkpoint(tmp_path)
    rel_dir = tmp_path / "saved_wall_oss_05_rtc_mature"
    rel_cfg = WallOSS05Config(
        pretrained_name_or_path=str(raw_dir),
        dtype="float32",
        vlm_config=adapt_wall_oss_05_raw_config(json.loads((raw_dir / "config.json").read_text(encoding="utf-8"))),
        input_features=base_cfg.input_features,
        output_features=base_cfg.output_features,
        chunk_size=32,
        n_action_steps=32,
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        action_feature_names=list(B601_JOINT_ACTION_NAMES),
        state_to_action_scale=list(B601_STATE_TO_ACTION_SCALE),
        device="cpu",
    )
    rel_policy = WallOSS05Policy(rel_cfg)
    rel_policy.load_state_dict(base_policy.state_dict(), strict=True)
    rel_pre, rel_post = make_wall_oss_05_pre_post_processors(rel_cfg, dataset_stats=stats)
    rel_policy.save_pretrained(rel_dir)
    rel_pre.save_pretrained(rel_dir)
    rel_post.save_pretrained(rel_dir)

    # 1) Verify short prefix hold-padding & virtual zeroing in build_model_space_rtc_condition
    short_prev = torch.tensor(
        [[0.1 * (i + 1) if j < 7 else 99.0 for j in range(26)] for i in range(3)],
        dtype=torch.float32,
    )
    dof_mask = torch.zeros((1, 32, 26), dtype=torch.float32)
    dof_mask[:, :, :7] = 1.0
    cond = build_model_space_rtc_condition(
        short_prev,
        dof_mask=dof_mask,
        action_horizon=32,
        action_dim=26,
        committed_steps=2,
        guidance_horizon=8,
        max_guidance=10.0,
        guidance_mode="lerobot",
        schedule=RTCAttentionSchedule.LINEAR,
    )
    assert torch.allclose(cond.prefix[0, :3, :7], short_prev[:, :7], atol=0.0, rtol=0.0)
    assert torch.allclose(cond.prefix[0, 3:8, :7], short_prev[-1:, :7].expand(5, 7), atol=0.0, rtol=0.0)
    assert torch.allclose(cond.prefix[0, 8:, :7], torch.zeros(24, 7), atol=0.0, rtol=0.0)
    assert torch.allclose(cond.prefix[:, :, 7:], torch.zeros(1, 32, 19), atol=0.0, rtol=0.0)
    assert torch.allclose(cond.weights[0, :2, 0], torch.ones(2), atol=0.0, rtol=0.0)
    assert torch.allclose(cond.weights[0, 8:, 0], torch.zeros(24), atol=0.0, rtol=0.0)

    # 2) Verify virtual-channel zero flow & 100.0 virtual spike invariance in both lerobot & pi_vjp modes
    s_0 = torch.tensor([0.1, -0.2, 0.3, -0.4, 0.5, -0.1, 0.8], dtype=torch.float32)
    img_front = torch.zeros(3, 28, 28, dtype=torch.float32)
    img_side = torch.zeros(3, 28, 28, dtype=torch.float32)

    for mode in ("lerobot", "pi_vjp"):
        cfg_m = load_wall_oss_05_config_from_dir(
            rel_dir,
            cli_overrides=[
                "--inference_padding=zero",
                "--rtc_config.enabled=true",
                "--rtc_config.execution_horizon=8",
                "--rtc_config.max_guidance_weight=10.0",
                "--rtc_config.prefix_attention_schedule=LINEAR",
                f"--rtc_guidance_mode={mode}",
            ],
        )
        pol_m = WallOSS05Policy.from_pretrained(rel_dir, config=cfg_m)
        pol_m.eval()
        pre_m, _ = make_pre_post_processors(cfg_m, pretrained_path=rel_dir)
        with torch.inference_mode():
            batch_m = pre_m(
                {
                    "observation.state": s_0,
                    "observation.images.front": img_front,
                    "observation.images.side": img_side,
                    "task": "Unscrew light bulb",
                }
            )
            torch.manual_seed(123)
            noise = torch.randn(1, 32, 26, dtype=torch.float32).clamp(-2.0, 2.0)
            prev_clean = torch.zeros(1, 10, 26, dtype=torch.float32)
            prev_clean[:, :, :7] = 0.25
            prev_spiked = prev_clean.clone()
            prev_spiked[:, :, 7:] = 100.0
            out_clean = pol_m.predict_action_chunk(
                batch_m,
                noise=noise,
                inference_delay=3,
                prev_chunk_left_over=prev_clean,
                execution_horizon=8,
            )
            out_spiked = pol_m.predict_action_chunk(
                batch_m,
                noise=noise,
                inference_delay=3,
                prev_chunk_left_over=prev_spiked,
                execution_horizon=8,
            )
            assert float(out_clean[0, :, 7:].abs().max()) < 5e-3
            assert torch.allclose(out_clean, out_spiked, atol=0.0, rtol=0.0)
            assert all(p.requires_grad for p in pol_m.parameters())

    # 3) Verify non-blocking hold on temporary queue starvation + consumption-bounded merge_delay
    cfg_hold = load_wall_oss_05_config_from_dir(
        rel_dir,
        cli_overrides=[
            "--rtc_config.enabled=true",
            "--rtc_fps=30.0",
            "--rtc_action_queue_size_to_get_new_actions=4",
            "--rtc_latency_budget_s=0.0",
            "--rtc_guard_s=0.0",
        ],
    )
    pol_h = WallOSS05Policy.from_pretrained(rel_dir, config=cfg_hold)
    pol_h.eval()
    pre_h, post_h = make_pre_post_processors(cfg_hold, pretrained_path=rel_dir)

    b_probe = pre_h(
        {"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"}
    )
    assert "input_ids" not in b_probe and WALL_OSS_LAZY_TOKENIZER in b_probe
    b_train = pre_h(
        {
            "observation.state": s_0,
            "observation.images.front": img_front,
            "observation.images.side": img_side,
            "action": torch.zeros(7, dtype=torch.float32),
            "task": "Unscrew light bulb",
        }
    )
    assert "input_ids" in b_train and WALL_OSS_LAZY_TOKENIZER not in b_train

    tok_step_h = next(step for step in pre_h.steps if isinstance(step, WallOSS05TokenizerStep))
    tok_calls = 0
    orig_tokenize_obs = tok_step_h._tokenize_observations

    def counted_tokenize_obs(*args, **kwargs):
        nonlocal tok_calls
        tok_calls += 1
        return orig_tokenize_obs(*args, **kwargs)

    monkeypatch.setattr(tok_step_h, "_tokenize_observations", counted_tokenize_obs)

    orig_predict = pol_h.predict_action_chunk
    orig_merge = pol_h._rtc_action_queue.merge
    worker1_started = threading.Event()
    allow_worker1_finish = threading.Event()
    worker1_merged = threading.Event()
    calls: list[dict] = []
    merge_delays: list[int] = []

    def traced_merge(original_actions, processed_actions, real_delay, action_index_before_inference=None):
        merge_delays.append(int(real_delay))
        orig_merge(original_actions, processed_actions, real_delay, action_index_before_inference)
        if len(calls) >= 2:
            worker1_merged.set()

    def traced_predict(batch, *, noise=None, **kwargs):
        idx = len(calls)
        out = orig_predict(batch, noise=noise, **kwargs)
        calls.append({"idx": idx, "out": out.detach().clone()})
        if idx == 1:
            worker1_started.set()
            assert allow_worker1_finish.wait(timeout=5.0)
        return out

    monkeypatch.setattr(pol_h._rtc_action_queue, "merge", traced_merge)
    monkeypatch.setattr(pol_h, "predict_action_chunk", traced_predict)

    with torch.inference_mode():
        # Ticks 0..27 drain 32 -> 4 remaining
        for tick in range(28):
            bk = pre_h({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
            _ = post_h(pol_h.select_action(bk))
        assert len(calls) == 1
        assert pol_h._rtc_action_queue.qsize() == 4

        # Tick 28 (qsize==4 <= 4) launches blocked Worker 1 and pops index 28; ticks 29..31 drain to empty
        for tick in range(28, 32):
            bk = pre_h({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
            last_act = post_h(pol_h.select_action(bk))
        assert worker1_started.wait(timeout=5.0)
        assert pol_h._rtc_action_queue.qsize() == 0
        idx_before_holds = pol_h._rtc_action_queue.get_action_index()

        # Ticks 32..34 run during starvation while Worker 1 is still blocked -> non-blocking hold!
        t_hold_start = time.perf_counter()
        for _ in range(3):
            bk = pre_h({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
            held = post_h(pol_h.select_action(bk))
            assert torch.allclose(held, last_act, atol=1e-5)
        assert (time.perf_counter() - t_hold_start) < 0.25
        assert pol_h._rtc_action_queue.get_action_index() == idx_before_holds

        # Wait > 6 ticks at 30 Hz so elapsed > consumed (4), then release Worker 1
        time.sleep(0.18)
        allow_worker1_finish.set()
        assert worker1_merged.wait(timeout=5.0)
        pol_h._join_finished_rtc_worker()

        assert merge_delays[-1] == 4
        b_next = pre_h({"observation.state": s_0, "observation.images.front": img_front, "observation.images.side": img_side, "task": "Unscrew light bulb"})
        a_next = post_h(pol_h.select_action(b_next))
        rel_h = b_next[EVO_RLT_ANCHOR_CTX_KEY].step
        rel_h.set_post_anchor(s_0)
        assert torch.allclose(a_next, post_h(calls[1]["out"][0, 4:5].clone()), atol=1e-5)
        assert len(calls) == 2 and tok_calls == 2


def test_wall_oss_05_non_rtc_lazy_tokenization_and_batched_tokenize(tmp_path, monkeypatch):
    from lerobot.policies.factory import make_pre_post_processors

    from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import (
        load_wall_oss_05_config_from_dir,
    )
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.modeling_wall_oss_05 import WallOSS05Policy
    from evo_rlt.adapters.lerobot.policies.wall_oss_05.processor_wall_oss_05 import (
        WALL_OSS_LAZY_TOKENIZER,
        WallOSS05TokenizerStep,
    )

    _raw_dir, saved_dir, _cfg, _wall_policy, _pre, _post, _stats = _make_tiny_saved_wall_checkpoint(tmp_path)
    cfg = load_wall_oss_05_config_from_dir(saved_dir)
    assert cfg.rtc_config is None
    policy = WallOSS05Policy.from_pretrained(saved_dir, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=saved_dir)

    s_0 = torch.linspace(-0.2, 0.2, 7, dtype=torch.float32)
    img_front = torch.rand(3, 28, 28)
    img_side = torch.rand(3, 28, 28)

    infer_batch = pre(
        {
            "observation.state": s_0,
            "observation.images.front": img_front,
            "observation.images.side": img_side,
            "task": "Unscrew light bulb",
        }
    )
    assert "input_ids" not in infer_batch and WALL_OSS_LAZY_TOKENIZER in infer_batch

    train_batch = pre(
        {
            "observation.state": s_0,
            "observation.images.front": img_front,
            "observation.images.side": img_side,
            "action": torch.zeros(7, dtype=torch.float32),
            "task": "Unscrew light bulb",
        }
    )
    assert "input_ids" in train_batch and WALL_OSS_LAZY_TOKENIZER not in train_batch

    tok_step = next(step for step in pre.steps if isinstance(step, WallOSS05TokenizerStep))
    assert tok_step._lazy_inference is True
    tok_calls = 0
    orig_tokenize_obs = tok_step._tokenize_observations

    def counted_tokenize_obs(*args, **kwargs):
        nonlocal tok_calls
        tok_calls += 1
        return orig_tokenize_obs(*args, **kwargs)

    monkeypatch.setattr(tok_step, "_tokenize_observations", counted_tokenize_obs)

    # Across one full chunk of n_action_steps, tokenization should run exactly once.
    n_steps = min(4, int(cfg.n_action_steps))
    policy.config.n_action_steps = n_steps
    policy.reset()
    for _ in range(n_steps):
        b = pre(
            {
                "observation.state": s_0,
                "observation.images.front": img_front,
                "observation.images.side": img_side,
                "task": "Unscrew light bulb",
            }
        )
        act = post(policy.select_action(b))
        assert act.shape == (1, 7)
    assert tok_calls == 1

    # Collated batch_size=2 lazy tokenization (matching RecordingOnlineReplay.encode_pending).
    b1 = pre(
        {
            "observation.state": s_0,
            "observation.images.front": img_front,
            "observation.images.side": img_side,
            "task": "Unscrew light bulb",
        }
    )
    b2 = pre(
        {
            "observation.state": s_0 + 0.05,
            "observation.images.front": img_front,
            "observation.images.side": img_side,
            "task": "Unscrew light bulb",
        }
    )
    collated = {}
    for k, v0 in b1.items():
        if isinstance(v0, torch.Tensor) and v0.ndim >= 1 and v0.shape[0] == 1:
            collated[k] = torch.cat([b1[k], b2[k]], dim=0)
        elif isinstance(v0, list):
            collated[k] = list(b1[k]) + list(b2[k])
        else:
            collated[k] = v0
    assert WALL_OSS_LAZY_TOKENIZER in collated and "input_ids" not in collated
    tok_step.tokenize_batch(collated)
    assert "input_ids" in collated and WALL_OSS_LAZY_TOKENIZER not in collated
    assert collated["input_ids"].shape[0] == 2
    assert tok_calls == 2
