from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image

from lerobot.configs.types import FeatureType, NormalizationMode, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    AddBatchDimensionProcessorStep,
    ComplementaryDataProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    ObservationProcessorStep,
    PolicyAction,
    PolicyActionProcessorStep,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RenameObservationsProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import (
    ACTION,
    OBS_STATE,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)

from evo_rlt.adapters.lerobot.policies.relative_action_processor import (
    EvoRLTAbsoluteActionsProcessorStep,
    EvoRLTRelativeActionsProcessorStep,
    reconnect_relative_absolute_steps,
    resolve_state_to_action_scale,
)
from evo_rlt.adapters.lerobot.policies.wall_oss_05.configuration_wall_oss_05 import WallOSS05Config

if TYPE_CHECKING:
    from transformers import Qwen2_5_VLProcessor

log = logging.getLogger(__name__)

WALL_OSS_ACTION_TOKEN = "<|action|>"
WALL_OSS_IMAGE_TOKEN = "<|image_pad|>"
WALL_OSS_PROPRIO_TOKEN = "<|propri|>"
_TEXT_TARGET_START = "<|wall_text_target_start|>"
_TEXT_TARGET_END = "<|wall_text_target_end|>"
WALL_OSS_PREDICT_ACTIONS = "wall_oss_05.predict_actions"
WALL_OSS_LAZY_TOKENIZER = "_wall_oss_05_lazy_tokenizer"
_CAMERA_LABELS = {
    "face_view": "front view",
    "right_wrist_view": "right wrist view",
    "left_wrist_view": "left wrist view",
}


def _register_step_if_missing(name: str):
    def decorator(cls: type) -> type:
        if name not in ProcessorStepRegistry._registry:
            return ProcessorStepRegistry.register(name=name)(cls)
        cls._registry_name = name
        return cls

    return decorator


def _split_hub_reference(processor_name: str, revision: str | None) -> tuple[str, str | None]:
    path = Path(processor_name)
    if path.exists():
        return str(path), revision
    if "@" in processor_name and not processor_name.startswith("/"):
        repo_id, inline_rev = processor_name.split("@", 1)
        return repo_id, revision or inline_rev
    return processor_name, revision


def _semantic_message_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_semantic_messages(
    messages: Any,
    *,
    policy_name: str,
    batch_size: int,
) -> list[list[Mapping[str, Any]]]:
    if not isinstance(messages, list):
        raise TypeError(f"{policy_name} expected messages_rendered list, got {type(messages)}.")
    if len(messages) == batch_size and all(isinstance(row, list) for row in messages):
        return messages
    if batch_size == 1 and all(isinstance(item, Mapping) for item in messages):
        return [messages]
    raise ValueError(f"{policy_name} expected messages_rendered for batch_size={batch_size}.")


def _require_single_text_output(outputs: list[str], *, policy_name: str) -> str:
    if len(outputs) != 1:
        raise ValueError(f"{policy_name} generate_text requires batch_size=1, got {len(outputs)}.")
    return outputs[0]


def _load_qwen_processor(repo_id: str, revision: str | None = None):
    from transformers import Qwen2_5_VLProcessor

    kwargs: dict[str, Any] = {}
    if revision is not None:
        kwargs["revision"] = revision
        kwargs["code_revision"] = revision
    if Path(repo_id).is_dir():
        kwargs["local_files_only"] = True

    try:
        proc = Qwen2_5_VLProcessor.from_pretrained(repo_id, fix_mistral_regex=True, **kwargs)
    except TypeError:
        proc = Qwen2_5_VLProcessor.from_pretrained(repo_id, **kwargs)

    proc.tokenizer.add_tokens([WALL_OSS_PROPRIO_TOKEN, WALL_OSS_ACTION_TOKEN])
    proc.tokenizer.padding_side = "left"
    return proc


@_register_step_if_missing("render_runtime_messages_processor")
@dataclass
class RenderRuntimeMessagesStep(ProcessorStep):
    """Compatibility step for upstream lerobot/wall-oss-0.5 processor JSONs."""

    recipe: dict[str, Any] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def get_config(self) -> dict[str, Any]:
        return {"recipe": self.recipe}


@_register_step_if_missing("render_training_messages_processor")
@dataclass
class RenderTrainingMessagesStep(ProcessorStep):
    """Compatibility step for upstream lerobot/wall-oss-0.5 processor JSONs."""

    recipe: dict[str, Any] | None = None

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def get_config(self) -> dict[str, Any]:
        return {"recipe": self.recipe}


@dataclass
@_register_step_if_missing("wall_oss_05_tokenizer")
class WallOSS05TokenizerStep(ProcessorStep):
    """Create all Qwen text/image token tensors before WALL-OSS-0.5 policy execution."""

    processor_name: str
    camera_key_mapping: dict[str, str]
    chunk_size: int = 32
    max_state_dim: int = 26
    action_dim: int = 26
    tokenizer_max_length: int = 1000
    revision: str | None = None
    _processor: Any = field(default=None, init=False, repr=False)
    _lazy_inference: bool = field(default=True, init=False, repr=False)

    def get_config(self) -> dict[str, Any]:
        return {
            "processor_name": self.processor_name,
            "camera_key_mapping": self.camera_key_mapping,
            "chunk_size": self.chunk_size,
            "max_state_dim": self.max_state_dim,
            "action_dim": self.action_dim,
            "tokenizer_max_length": self.tokenizer_max_length,
            "revision": self.revision,
        }

    def _get_processor(self) -> Qwen2_5_VLProcessor:
        if self._processor is not None:
            return self._processor
        repo_id, revision = _split_hub_reference(self.processor_name, self.revision)
        self._processor = _load_qwen_processor(repo_id, revision=revision)
        return self._processor

    @staticmethod
    def _image_to_pil(image: torch.Tensor) -> Image.Image:
        if image.ndim == 4:
            image = image[-1]
        if image.ndim != 3:
            raise ValueError(f"Expected CHW image, got shape {tuple(image.shape)}.")
        image = image.detach().cpu()
        if image.shape[0] in (1, 3, 4):
            image = image.permute(1, 2, 0)
        if image.dtype.is_floating_point:
            image = image.clamp(0, 1).mul(255).round()
        pil = Image.fromarray(image.to(torch.uint8).numpy())
        width, height = pil.size
        size = (448, int(448 * height / width)) if width > height else (int(448 * width / height), 448)
        return pil.resize(size)

    def _observation_prompt(self) -> str:
        prompt = "Observation:"
        for camera_name in self.camera_key_mapping.values():
            label = _CAMERA_LABELS.get(camera_name, camera_name.replace("_", " "))
            prompt += f" {label}: <|vision_start|>{WALL_OSS_IMAGE_TOKEN}<|vision_end|>"
        return prompt

    def _flow_prompt(self, task: str) -> tuple[str, str]:
        prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{self._observation_prompt()}\n"
            f"Instruction: {task}\nPredict the next action in robot action.\n"
            f"Proprioception: {WALL_OSS_PROPRIO_TOKEN}\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
        return prompt, WALL_OSS_ACTION_TOKEN * self.chunk_size

    @staticmethod
    def _message_content(message: Mapping[str, Any]) -> str:
        content = _semantic_message_content_text(message.get("content"))
        say_texts = []
        for call in message.get("tool_calls") or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            if function.get("name") != "say":
                continue
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    arguments = {}
            if isinstance(arguments, dict) and arguments.get("text"):
                say_texts.append(str(arguments["text"]))
        suffix = "".join(f"<say>{value}</say>" for value in say_texts)
        return f"{content}\n{suffix}" if content and suffix else content or suffix

    def _recipe_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        streams: list[str | None],
        targets: list[int],
        task: str,
    ) -> tuple[str, str, bool]:
        if len(messages) != len(streams):
            raise ValueError("Recipe messages and message streams must have equal length.")
        if any(index < 0 or index >= len(messages) for index in targets):
            raise ValueError("Recipe target message index is out of range.")
        predict_actions = any(stream == "low_level" for stream in streams)
        if predict_actions and not targets:
            prefix, postfix = self._flow_prompt(task)
            return prefix, postfix, True

        target_set = set(targets)
        prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        observation_injected = False
        for index, message in enumerate(messages):
            role = str(message.get("role", "user"))
            content = self._message_content(message)
            if _TEXT_TARGET_START in content or _TEXT_TARGET_END in content:
                raise ValueError("Recipe content contains a reserved Wall text-target marker.")
            if role == "user" and not observation_injected:
                content = f"{self._observation_prompt()}\n{content}"
                observation_injected = True
            prompt += f"<|im_start|>{role}\n"
            prompt += (
                f"{_TEXT_TARGET_START}{content}<|im_end|>{_TEXT_TARGET_END}\n"
                if index in target_set
                else f"{content}<|im_end|>\n"
            )
        if not observation_injected:
            system = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            prompt = (
                f"{system}<|im_start|>user\n{self._observation_prompt()}<|im_end|>\n"
                + prompt.removeprefix(system)
            )
        postfix = ""
        if predict_actions:
            prompt += (
                f"<|im_start|>user\nInstruction: {task}\n"
                f"Predict the next action in robot action.\nProprioception: {WALL_OSS_PROPRIO_TOKEN}\n"
                "<|im_end|>\n<|im_start|>assistant\n"
            )
            postfix = WALL_OSS_ACTION_TOKEN * self.chunk_size
        return prompt, postfix, predict_actions

    @staticmethod
    def _target_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
        clean, spans, cursor, clean_length = [], [], 0, 0
        while True:
            start = text.find(_TEXT_TARGET_START, cursor)
            if start < 0:
                clean.append(text[cursor:])
                break
            prefix = text[cursor:start]
            clean.append(prefix)
            clean_length += len(prefix)
            payload_start = start + len(_TEXT_TARGET_START)
            end = text.find(_TEXT_TARGET_END, payload_start)
            if end < 0:
                raise ValueError("Wall text-target start marker has no matching end marker.")
            payload = text[payload_start:end]
            clean.append(payload)
            spans.append((clean_length, clean_length + len(payload)))
            clean_length += len(payload)
            cursor = end + len(_TEXT_TARGET_END)
        return "".join(clean), spans

    @staticmethod
    def _batched(value: Any, batch_size: int, name: str) -> list[list[Any]]:
        if not isinstance(value, list):
            raise TypeError(f"{name} must be a list.")
        if len(value) == batch_size and all(isinstance(row, list) for row in value):
            return value
        if batch_size == 1:
            return [value]
        raise ValueError(f"Expected {name} for exactly {batch_size} samples.")

    def _validate_inputs(
        self,
        observation: Mapping[str, Any],
        complementary: Mapping[str, Any],
    ) -> tuple[torch.Tensor, list[str]]:
        state = observation.get(OBS_STATE)
        if not isinstance(state, torch.Tensor):
            raise ValueError("Wall-OSS-0.5 requires tensor observation.state before tokenization.")
        if state.ndim == 1:
            state = state.unsqueeze(0)
        if state.ndim == 3:
            state = state[:, -1]
        if state.ndim != 2 or state.shape[-1] != self.max_state_dim:
            raise ValueError(f"Expected canonical state shaped (B,{self.max_state_dim}), got {tuple(state.shape)}.")
        batch_size = state.shape[0]
        tasks = complementary.get("task")
        tasks = [tasks] * batch_size if isinstance(tasks, str) else tasks
        if (
            not isinstance(tasks, list)
            or len(tasks) != batch_size
            or not all(isinstance(task, str) for task in tasks)
        ):
            raise ValueError(f"Expected exactly {batch_size} task strings.")

        missing_keys = [key for key in self.camera_key_mapping if key not in observation]
        if missing_keys:
            raise KeyError(f"Missing expected Wall-OSS-0.5 camera keys in observation: {missing_keys}")
        return state, tasks

    def _tokenize_observations(
        self,
        observation: Mapping[str, Any],
        complementary: Mapping[str, Any],
    ) -> dict[str, Any]:
        processor = self._get_processor()
        state, tasks = self._validate_inputs(observation, complementary)
        batch_size = state.shape[0]

        images = [
            self._image_to_pil(observation[key][row])
            for row in range(batch_size)
            for key in self.camera_key_mapping
        ]
        image_inputs = processor.image_processor(images=images, return_tensors="pt")
        messages = complementary.get("messages_rendered")
        prefixes, postfixes, predict_actions = [], [], []
        if messages is None:
            for task in tasks:
                prefix, postfix = self._flow_prompt(task)
                prefixes.append(prefix)
                postfixes.append(postfix)
                predict_actions.append(True)
        else:
            messages_batch = _normalize_semantic_messages(
                messages, policy_name="Wall-OSS-0.5", batch_size=batch_size
            )
            streams_value = complementary.get("message_streams")
            targets_value = complementary.get("target_message_indices")
            generation = streams_value is None and targets_value is None
            streams_batch = (
                [[None] * len(row) for row in messages_batch]
                if generation
                else self._batched(streams_value or [], batch_size, "message_streams")
            )
            targets_batch = (
                [[] for _ in messages_batch]
                if generation
                else self._batched(targets_value or [], batch_size, "target_message_indices")
            )
            for row, streams, targets, task in zip(
                messages_batch, streams_batch, targets_batch, tasks, strict=True
            ):
                prefix, postfix, predicts = self._recipe_prompt(row, streams, targets, task)
                if generation:
                    prefix += "<|im_start|>assistant\n"
                prefixes.append(prefix)
                postfixes.append(postfix)
                predict_actions.append(predicts)

        expanded = list(prefixes)
        image_index = 0
        merge_size = int(processor.image_processor.merge_size)
        for text_index, text in enumerate(expanded):
            while WALL_OSS_IMAGE_TOKEN in text:
                count = int(image_inputs["image_grid_thw"][image_index].prod() // merge_size**2)
                text = text.replace(WALL_OSS_IMAGE_TOKEN, "<|wall_image_placeholder|>" * count, 1)
                image_index += 1
            expanded[text_index] = text.replace("<|wall_image_placeholder|>", WALL_OSS_IMAGE_TOKEN)

        bins = np.linspace(-1, 1, 513)[:-1]
        state_np: np.ndarray = state.detach().cpu().numpy()
        discrete = np.asarray(np.digitize(state_np, bins=bins)) - 1
        for index, text in enumerate(expanded):
            expanded[index] = text.replace(WALL_OSS_PROPRIO_TOKEN, " ".join(map(str, discrete[index])))
        texts, target_spans = [], []
        for prefix, postfix in zip(expanded, postfixes, strict=True):
            clean, spans = self._target_spans(prefix + postfix)
            texts.append(clean)
            target_spans.append(spans)
        has_targets = any(target_spans)
        text_inputs = processor.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            truncation=True,
            max_length=self.tokenizer_max_length,
            return_offsets_mapping=has_targets,
        )
        input_ids = text_inputs["input_ids"]
        action_token_id = processor.tokenizer.convert_tokens_to_ids(WALL_OSS_ACTION_TOKEN)
        produced: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": text_inputs["attention_mask"],
            "pixel_values": image_inputs["pixel_values"],
            "image_grid_thw": image_inputs["image_grid_thw"],
            "moe_token_types": input_ids == action_token_id,
            "dof_mask": (torch.arange(self.max_state_dim) < self.action_dim)
            .expand(batch_size, self.chunk_size, -1)
            .clone(),
            WALL_OSS_PREDICT_ACTIONS: torch.tensor(predict_actions, dtype=torch.bool),
        }
        if has_targets:
            offsets = text_inputs["offset_mapping"]
            labels = torch.full_like(input_ids, -100)
            for batch_index, spans in enumerate(target_spans):
                for start, end in spans:
                    overlap = (
                        (offsets[batch_index, :, 1] > start)
                        & (offsets[batch_index, :, 0] < end)
                        & text_inputs["attention_mask"][batch_index].bool()
                    )
                    labels[batch_index, overlap] = input_ids[batch_index, overlap]
            labels[labels == action_token_id] = -100
            if processor.tokenizer.pad_token_id is not None:
                labels[labels == processor.tokenizer.pad_token_id] = -100
            produced["text_labels"] = labels
        return produced

    def tokenize_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Materialize Qwen vision/text tokens on demand for deferred inference batches."""
        if "input_ids" in batch:
            batch.pop(WALL_OSS_LAZY_TOKENIZER, None)
            return batch
        observation = {
            k: batch[k] for k in (OBS_STATE, *self.camera_key_mapping.keys()) if k in batch
        }
        complementary = {
            k: batch[k]
            for k in ("task", "messages_rendered", "message_streams", "target_message_indices")
            if k in batch
        }
        produced = self._tokenize_observations(observation, complementary)
        state = batch.get(OBS_STATE)
        target_device = state.device if isinstance(state, torch.Tensor) else torch.device("cpu")
        non_blocking = target_device.type == "cuda"
        for k, v in produced.items():
            if isinstance(v, torch.Tensor) and v.device != target_device:
                v = v.to(target_device, non_blocking=non_blocking)
            batch[k] = v
        batch.pop(WALL_OSS_LAZY_TOKENIZER, None)
        return batch

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        observation = dict(transition.get(TransitionKey.OBSERVATION) or {})
        complementary = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA) or {})
        self._validate_inputs(observation, complementary)
        if (
            self._lazy_inference
            and transition.get(TransitionKey.ACTION) is None
            and complementary.get("messages_rendered") is None
        ):
            complementary[WALL_OSS_LAZY_TOKENIZER] = self
        else:
            complementary.update(self._tokenize_observations(observation, complementary))
        transition[TransitionKey.COMPLEMENTARY_DATA] = complementary
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@_register_step_if_missing("wall_oss_05_task_passthrough")
class WallOSS05TaskPassthrough(ComplementaryDataProcessorStep):
    """Validate language input without rewriting it."""

    def complementary_data(self, complementary_data: dict[str, Any]) -> dict[str, Any]:
        if "task" not in complementary_data:
            raise KeyError("Wall-OSS-0.5 requires the already-selected LeRobot task string.")
        task = complementary_data["task"]
        if not isinstance(task, str) and not (
            isinstance(task, list) and all(isinstance(value, str) for value in task)
        ):
            raise TypeError("task must be a string or a list of strings.")
        return complementary_data

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@dataclass
@_register_step_if_missing("wall_oss_05_pad_state")
class WallOSS05PadStateProcessorStep(ObservationProcessorStep):
    """Zero-pad normalized state to the fixed 26D Wall-OSS contract."""

    max_state_dim: int = 26

    def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        if OBS_STATE not in observation:
            return observation
        state = observation[OBS_STATE]
        state_dim = state.shape[-1]
        if state_dim > self.max_state_dim:
            raise ValueError(
                f"Wall-OSS-0.5 state has {state_dim} dims, which exceeds max_state_dim={self.max_state_dim}."
            )
        if state_dim < self.max_state_dim:
            observation = dict(observation)
            observation[OBS_STATE] = torch.nn.functional.pad(state, (0, self.max_state_dim - state_dim))
        return observation

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        new_features = {ft: feats.copy() for ft, feats in features.items()}
        obs_feats = new_features.setdefault(PipelineFeatureType.OBSERVATION, {})
        if OBS_STATE in obs_feats:
            obs_feats[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(self.max_state_dim,))
        return new_features

    def get_config(self) -> dict[str, Any]:
        return {"max_state_dim": self.max_state_dim}


@dataclass
@_register_step_if_missing("wall_oss_05_pad_action")
class WallOSS05PadActionProcessorStep(ProcessorStep):
    """Zero-pad normalized training actions to the fixed 26D Wall-OSS contract."""

    max_action_dim: int = 26

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        if not isinstance(action, torch.Tensor):
            raise ValueError(f"Wall-OSS-0.5 action should be a PolicyAction tensor, got {type(action)}.")
        action_dim = action.shape[-1]
        if action_dim > self.max_action_dim:
            raise ValueError(
                f"Wall-OSS-0.5 action has {action_dim} dims, which exceeds max_action_dim={self.max_action_dim}."
            )
        if action_dim == self.max_action_dim:
            return transition
        new_transition = transition.copy()
        new_transition[TransitionKey.ACTION] = torch.nn.functional.pad(
            action, (0, self.max_action_dim - action_dim)
        )
        return new_transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        new_features = {ft: feats.copy() for ft, feats in features.items()}
        action_feats = new_features.setdefault(PipelineFeatureType.ACTION, {})
        action_feats[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(self.max_action_dim,))
        return new_features

    def get_config(self) -> dict[str, Any]:
        return {"max_action_dim": self.max_action_dim}


@dataclass
@_register_step_if_missing("wall_oss_05_crop_action")
class WallOSS05CropActionProcessorStep(PolicyActionProcessorStep):
    """Crop actions to the configured action feature width, independently of state."""

    action_dim: int = 26

    def action(self, action: PolicyAction) -> PolicyAction:
        return action[..., : self.action_dim]

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        new_features = {ft: feats.copy() for ft, feats in features.items()}
        action_feats = new_features.setdefault(PipelineFeatureType.ACTION, {})
        action_feats[ACTION] = PolicyFeature(type=FeatureType.ACTION, shape=(self.action_dim,))
        return new_features

    def get_config(self) -> dict[str, Any]:
        return {"action_dim": self.action_dim}


@_register_step_if_missing("wall_oss_05_clamp_normalized")
class WallOSS05ClampNormalizedProcessorStep(ProcessorStep):
    """Match Wall's clipped q01/q99 normalization after the standard LeRobot normalizer."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        output = transition.copy()
        observation = output.get(TransitionKey.OBSERVATION)
        if observation is not None and OBS_STATE in observation:
            observation = dict(observation)
            observation[OBS_STATE] = observation[OBS_STATE].clamp(-1, 1)
            output[TransitionKey.OBSERVATION] = observation
        action = output.get(TransitionKey.ACTION)
        if isinstance(action, torch.Tensor):
            output[TransitionKey.ACTION] = action.clamp(-1, 1)
        return output

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def _configure_wall_quantile_eps(step: NormalizerProcessorStep | UnnormalizerProcessorStep) -> None:
    """Divide constant dimensions by 1 during q01/q99 normalization while leaving unnormalization exact."""
    if all(
        mode in {NormalizationMode.IDENTITY, NormalizationMode.QUANTILES} for mode in step.norm_map.values()
    ):
        step.eps = 0.0 if isinstance(step, UnnormalizerProcessorStep) else 1.0


def apply_wall_oss_05_overrides(
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    *,
    preprocessor_overrides: dict[str, Any] | None = None,
    postprocessor_overrides: dict[str, Any] | None = None,
) -> None:
    """Apply LeRobot train/deploy overrides onto freshly constructed Wall-OSS-0.5 pipelines."""
    pre_ov = preprocessor_overrides or {}
    post_ov = postprocessor_overrides or {}

    for step in preprocessor.steps:
        if isinstance(step, RenameObservationsProcessorStep) and "rename_observations_processor" in pre_ov:
            ov = pre_ov["rename_observations_processor"]
            if "rename_map" in ov:
                step.rename_map = dict(ov["rename_map"] or {})
        elif isinstance(step, DeviceProcessorStep) and "device_processor" in pre_ov:
            ov = pre_ov["device_processor"]
            if "device" in ov:
                step.device = ov["device"]
            if "float_dtype" in ov:
                step.float_dtype = ov["float_dtype"]
            step.__post_init__()
        elif isinstance(step, NormalizerProcessorStep) and "normalizer_processor" in pre_ov:
            ov = pre_ov["normalizer_processor"]
            if "features" in ov and ov["features"] is not None:
                step.features = ov["features"]
            if "norm_map" in ov and ov["norm_map"] is not None:
                step.norm_map = ov["norm_map"]
            if "stats" in ov and ov["stats"] is not None:
                step.stats = ov["stats"]
            step.__post_init__()
        elif isinstance(step, WallOSS05TokenizerStep) and "wall_oss_05_tokenizer" in pre_ov:
            ov = pre_ov["wall_oss_05_tokenizer"]
            for field_name in (
                "processor_name",
                "camera_key_mapping",
                "chunk_size",
                "max_state_dim",
                "action_dim",
                "tokenizer_max_length",
                "revision",
            ):
                if field_name in ov:
                    setattr(step, field_name, ov[field_name])
            step._processor = None

    for step in postprocessor.steps:
        if isinstance(step, UnnormalizerProcessorStep) and "unnormalizer_processor" in post_ov:
            ov = post_ov["unnormalizer_processor"]
            if "features" in ov and ov["features"] is not None:
                step.features = ov["features"]
            if "norm_map" in ov and ov["norm_map"] is not None:
                step.norm_map = ov["norm_map"]
            if "stats" in ov and ov["stats"] is not None:
                step.stats = ov["stats"]
            step.__post_init__()
        elif isinstance(step, DeviceProcessorStep) and "device_processor" in post_ov:
            ov = post_ov["device_processor"]
            if "device" in ov:
                step.device = ov["device"]
            if "float_dtype" in ov:
                step.float_dtype = ov["float_dtype"]
            step.__post_init__()


def _is_rtc_enabled(config: WallOSS05Config) -> bool:
    rtc_cfg = getattr(config, "rtc_config", None)
    return bool(rtc_cfg is not None and rtc_cfg.enabled)


def reconcile_wall_oss_05_processors(
    config: WallOSS05Config,
    preprocessor: PolicyProcessorPipeline,
    postprocessor: PolicyProcessorPipeline,
    *,
    pretrained_path: str | Path | None = None,
    preprocessor_overrides: dict[str, Any] | None = None,
) -> tuple[PolicyProcessorPipeline, PolicyProcessorPipeline]:
    """Resolve native action widths, camera mapping, and offline tokenizer path."""
    if config.action_feature is None:
        raise ValueError("Wall-OSS-0.5 requires an action output feature.")
    action_dim = config.action_feature.shape[-1]

    explicit_tok_proc = bool(
        preprocessor_overrides
        and isinstance(preprocessor_overrides.get("wall_oss_05_tokenizer"), dict)
        and "processor_name" in preprocessor_overrides["wall_oss_05_tokenizer"]
    )
    local_asset_dir: str | None = None
    if not explicit_tok_proc:
        for candidate in (pretrained_path, getattr(config, "pretrained_path", None), config.pretrained_name_or_path):
            if candidate is None:
                continue
            p = Path(str(candidate))
            if p.is_dir() and (p / "tokenizer.json").is_file() and (
                (p / "preprocessor_config.json").is_file() or (p / "processor_config.json").is_file()
            ):
                local_asset_dir = str(p.resolve())
                break

    pre_steps = [
        step
        for step in preprocessor.steps
        if not isinstance(step, (WallOSS05PadStateProcessorStep, WallOSS05PadActionProcessorStep))
    ]
    for step in pre_steps:
        if isinstance(step, NormalizerProcessorStep):
            _configure_wall_quantile_eps(step)
        elif isinstance(step, WallOSS05TokenizerStep):
            step.action_dim = action_dim
            step.camera_key_mapping = dict(config.camera_key_mapping)
            step.chunk_size = config.chunk_size
            step.tokenizer_max_length = config.tokenizer_max_length
            step._lazy_inference = True
            if local_asset_dir is not None:
                step.processor_name = local_asset_dir
                step._processor = None

    insert_idx = next(
        (
            idx + 1
            for idx, step in enumerate(pre_steps)
            if isinstance(step, WallOSS05ClampNormalizedProcessorStep)
        ),
        next(
            (idx + 1 for idx, step in enumerate(pre_steps) if isinstance(step, NormalizerProcessorStep)),
            len(pre_steps),
        ),
    )
    pre_steps[insert_idx:insert_idx] = [
        WallOSS05PadStateProcessorStep(max_state_dim=config.max_state_dim),
        WallOSS05PadActionProcessorStep(max_action_dim=config.max_action_dim),
    ]
    preprocessor.steps = pre_steps

    post_steps = [
        step for step in postprocessor.steps if not isinstance(step, WallOSS05CropActionProcessorStep)
    ]
    for step in post_steps:
        if isinstance(step, UnnormalizerProcessorStep):
            _configure_wall_quantile_eps(step)
    crop_idx = next(idx for idx, step in enumerate(post_steps) if isinstance(step, UnnormalizerProcessorStep))
    post_steps.insert(crop_idx, WallOSS05CropActionProcessorStep(action_dim=action_dim))
    if config.postprocess_action_dim is not None:
        abs_idx = next(
            (idx for idx, step in enumerate(post_steps) if isinstance(step, AbsoluteActionsProcessorStep)),
            crop_idx + 1,
        )
        post_steps.insert(
            abs_idx + 1, WallOSS05CropActionProcessorStep(action_dim=config.postprocess_action_dim)
        )
    postprocessor.steps = post_steps
    reconnect_relative_absolute_steps(preprocessor, postprocessor)
    return preprocessor, postprocessor


def make_wall_oss_05_pre_post_processors(
    config: WallOSS05Config,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Build the serializable Wall-OSS-0.5 input/output pipelines on LeRobot 0.5.1."""
    if config.action_feature is None:
        raise ValueError("Wall-OSS-0.5 requires an action output feature.")

    norm_step = NormalizerProcessorStep(
        features={**config.input_features, **config.output_features},
        norm_map=config.normalization_mapping,
        stats=dataset_stats,
    )
    unnorm_step = UnnormalizerProcessorStep(
        features=config.output_features,
        norm_map=config.normalization_mapping,
        stats=dataset_stats,
    )
    _configure_wall_quantile_eps(norm_step)
    _configure_wall_quantile_eps(unnorm_step)

    action_dim = config.action_feature.shape[-1]
    relative_step = EvoRLTRelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=list(getattr(config, "relative_exclude_joints", ["gripper"])),
        action_names=getattr(config, "action_feature_names", None),
        state_to_action_scale=resolve_state_to_action_scale(policy_cfg=config),
    )
    tok_step = WallOSS05TokenizerStep(
        processor_name=config.pretrained_name_or_path,
        revision=config.tokenizer_revision,
        camera_key_mapping=dict(config.camera_key_mapping),
        chunk_size=config.chunk_size,
        max_state_dim=config.max_state_dim,
        action_dim=action_dim,
        tokenizer_max_length=config.tokenizer_max_length,
    )
    tok_step._lazy_inference = True
    input_steps: list[ProcessorStep] = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        WallOSS05TaskPassthrough(),
        relative_step,
        norm_step,
        WallOSS05ClampNormalizedProcessorStep(),
        WallOSS05PadStateProcessorStep(max_state_dim=config.max_state_dim),
        WallOSS05PadActionProcessorStep(max_action_dim=config.max_action_dim),
        tok_step,
        DeviceProcessorStep(device=config.device),
    ]
    output_steps: list[ProcessorStep] = [
        WallOSS05CropActionProcessorStep(action_dim=action_dim),
        unnorm_step,
        EvoRLTAbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        *(
            [WallOSS05CropActionProcessorStep(action_dim=config.postprocess_action_dim)]
            if config.postprocess_action_dim is not None
            else []
        ),
        DeviceProcessorStep(device="cpu"),
    ]

    preprocessor = PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
        steps=input_steps,
        name=POLICY_PREPROCESSOR_DEFAULT_NAME,
    )
    postprocessor = PolicyProcessorPipeline[PolicyAction, PolicyAction](
        steps=output_steps,
        name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    reconnect_relative_absolute_steps(preprocessor, postprocessor)
    return preprocessor, postprocessor
