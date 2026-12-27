"""Shared B601 data contract. Values remain in the recorded LeRobot command convention."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

JOINT_NAMES = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos",
    "wrist_yaw.pos", "wrist_roll.pos", "gripper.pos",
]
CAMERA_KEYS = {"primary": "observation.images.top", "wrist": "observation.images.wrist"}
IMAGE_SIZE = 224
CHUNK_SIZE = 16
LATENT_INDICES = {
    "current_proprio_latent_idx": 1, "current_wrist_image_latent_idx": 2,
    "current_image_latent_idx": 3, "action_latent_idx": 4,
    "future_proprio_latent_idx": 5, "future_wrist_image_latent_idx": 6,
    "future_image_latent_idx": 7, "value_latent_idx": 8,
}
PREPROCESS = {"image_size": IMAGE_SIZE, "color": "RGB", "flip_images": False,
              "use_jpeg_compression": False, "trained_with_image_aug": False,
              "resize": "PIL_bicubic_square"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def preprocess_rgb(image):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB HWC image, got {image.shape} {image.dtype}")
    if image.shape[:2] == (IMAGE_SIZE, IMAGE_SIZE):
        return np.ascontiguousarray(image)
    return np.asarray(Image.fromarray(image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))


def validate_stats(stats):
    for prefix in ("actions", "proprio"):
        for name in ("min", "max", "mean", "std", "median"):
            x = np.asarray(stats[f"{prefix}_{name}"], dtype=np.float32)
            if x.shape != (7,) or not np.isfinite(x).all():
                raise ValueError(f"Invalid statistic {prefix}_{name}")
        if np.any(np.asarray(stats[f"{prefix}_max"]) < np.asarray(stats[f"{prefix}_min"])):
            raise ValueError(f"Reversed {prefix} range")
    return stats


def normalize(values, stats, prefix):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != 7 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite {prefix} with last dimension 7")
    lo = np.asarray(stats[f"{prefix}_min"], dtype=np.float32)
    span = np.asarray(stats[f"{prefix}_max"], dtype=np.float32) - lo
    constant = span == 0
    result = 2 * (values - lo) / np.where(constant, 1, span) - 1
    return np.where(constant, 0, result).astype(np.float32)


def denormalize(values, stats, prefix):
    values = np.asarray(values, dtype=np.float32)
    lo = np.asarray(stats[f"{prefix}_min"], dtype=np.float32)
    hi = np.asarray(stats[f"{prefix}_max"], dtype=np.float32)
    return ((values + 1) * 0.5 * (hi - lo) + lo).astype(np.float32)


def calculate_stats(actions, proprio):
    stats = {}
    for name, x in (("actions", actions), ("proprio", proprio)):
        x = np.asarray(x, dtype=np.float64)
        for key, func in (("min", np.min), ("max", np.max), ("mean", np.mean),
                          ("std", np.std), ("median", np.median)):
            stats[f"{name}_{key}"] = func(x, axis=0).tolist()
    return validate_stats(stats)


def build_video(primary, wrist, future_primary=None, future_wrist=None):
    """33 VAE frames encode 9 slots; proprio/actions are injected after encoding."""
    primary, wrist = preprocess_rgb(primary), preprocess_rgb(wrist)
    blank = np.zeros_like(primary)
    future_primary = blank if future_primary is None else preprocess_rgb(future_primary)
    future_wrist = blank if future_wrist is None else preprocess_rgb(future_wrist)
    slots = [blank, wrist, primary, blank, blank, future_wrist, future_primary, blank]
    frames = np.concatenate([blank[None]] + [np.repeat(x[None], 4, axis=0) for x in slots])
    return np.ascontiguousarray(frames.transpose(3, 0, 1, 2))
