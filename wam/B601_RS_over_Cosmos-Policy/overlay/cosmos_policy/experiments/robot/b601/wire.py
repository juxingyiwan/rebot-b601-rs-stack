"""Lossless RGB transport shared by the frozen policy server and robot client."""
import base64
import io
import math

import numpy as np
from PIL import Image

TASK = "Grasp the yellow cube to the bowl"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
SCHEMA = "b601-v0-rgb-physical-state-recorded-action-v1"
MAX_BODY = 4 * 1024 * 1024


def encode_rgb(array):
    array = np.asarray(array)
    if array.dtype != np.uint8 or array.shape not in ((480, 640, 3), (224, 224, 3)):
        raise ValueError("Expected uint8 RGB 640x480 or 224x224")
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def decode_rgb(encoded):
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "PNG" or im.mode != "RGB" or im.size not in ((640, 480), (224, 224)):
            raise ValueError("Expected lossless RGB PNG 640x480 or 224x224")
        return np.asarray(im).copy()


def encode_request(observation, request_id, captured_at, task=TASK, seed=1, steps=5):
    return dict(schema=SCHEMA, request_id=request_id, captured_at=captured_at, task=task,
                seed=seed, steps=steps, proprio=np.asarray(observation["proprio"]).tolist(),
                primary_image=encode_rgb(observation["primary_image"]),
                wrist_image=encode_rgb(observation["wrist_image"]))


def decode_request(body, *, allowed_steps=(5,), allowed_tasks=None):
    if body.get("schema") != SCHEMA:
        raise ValueError("Incompatible observation/action contract")
    if not isinstance(body.get("request_id"), str) or not 1 <= len(body["request_id"]) <= 128:
        raise ValueError("Missing request ID")
    # Keep the legacy client default; servers bind this to their loaded bundle.
    if body.get("task") not in (allowed_tasks if allowed_tasks is not None else (TASK,)) or type(body.get("seed")) is not int or not 0 <= body["seed"] < 2**31:
        raise ValueError("Unsupported task or seed")
    if type(body.get('steps')) is not int or body['steps'] not in allowed_steps:
        raise ValueError('Unsupported denoising step count for this endpoint')
    if not isinstance(body.get("captured_at"), (int, float)) or not math.isfinite(body["captured_at"]):
        raise ValueError("Invalid capture timestamp")
    state = np.asarray(body["proprio"], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("Expected seven finite physical motor angles in degrees")
    return dict(proprio=state, primary_image=decode_rgb(body["primary_image"]),
                wrist_image=decode_rgb(body["wrist_image"]))


def validate_response(response, request_id, expected_model_sha256, adapter_version="base"):
    if (response.get("schema") != SCHEMA or response.get("request_id") != request_id
            or response.get("model_sha256") != expected_model_sha256
            or response.get("adapter_version", "base") != adapter_version):
        raise ValueError("Response identity/model mismatch")
    actions = np.asarray(response["actions"], dtype=np.float32)
    if actions.shape != (16, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    return actions
