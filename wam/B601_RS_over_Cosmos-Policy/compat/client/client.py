"""Replay and live observation client. Neither mode enables or commands motors."""
import os
import argparse
from runtime_config import load_profile
import gzip
import json
import math
import time
import threading
import uuid
from pathlib import Path

import numpy as np
import requests
from wire import JOINTS, encode_request, validate_response
from request_lifecycle import bounded_call, QueryCancelled, REQUEST_TIMEOUT_SECONDS, CONNECT_TIMEOUT_SECONDS

_PROFILE = None


def _get_profile():
    global _PROFILE
    if _PROFILE is None:
        _PROFILE = load_profile()
    return _PROFILE


def __getattr__(name):
    if name == "PROFILE":
        return _get_profile()
    if name == "MODEL_SHA":
        return _get_profile()["model_sha256"]
    if name == "TASK":
        return _get_profile()["task"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
ADAPTER_VERSION = os.environ.get('B601_ADAPTER_VERSION', 'base')
TOP = os.environ.get("B601_TOP_CAMERA", "")
WRIST = os.environ.get("B601_WRIST_CAMERA", "")
_transport=threading.local()


def configure_transport(*,persistent=True,compress=False,steps=5,cancel_event=None,on_retry=None,return_wam=False,wam_steps=1):
    """Configure this inference thread; legacy servers accept uncompressed JSON."""
    previous=getattr(_transport,'session',None)
    if previous is not None:previous.close()
    if type(steps) is not int or steps not in (1,2,3,5):raise ValueError('Unsupported denoising step count')
    _transport.persistent=persistent;_transport.compress=compress;_transport.session=None
    if type(return_wam) is not bool or type(wam_steps) is not int or wam_steps not in (1,2,3,5):raise ValueError("Invalid WAM settings")
    _transport.return_wam=return_wam;_transport.wam_steps=wam_steps
    _transport.steps=steps
    _transport.cancel_event=cancel_event
    _transport.on_retry=on_retry


def check_query_cancelled():
    cancel=getattr(_transport,'cancel_event',None)
    if cancel is not None and cancel.is_set():raise QueryCancelled('Operator stopped the pending request')


def post_once(endpoint,payload,headers,request_id):
    """One bounded attempt, matching WallX: never replay stale observations."""
    check_query_cancelled()
    session=transport_session()
    def exchange():
        response=None
        try:
            response=session.post(endpoint+'/act',data=payload,headers=headers,
                                  timeout=(CONNECT_TIMEOUT_SECONDS,REQUEST_TIMEOUT_SECONDS))
            response.raise_for_status()
            return response.json()
        finally:
            if response is not None and hasattr(response,'close'):response.close()
    try:
        result=bounded_call(exchange,cancel_event=getattr(_transport,'cancel_event',None))
        check_query_cancelled()
        return result,1
    except Exception:
        close_transport()
        raise


def close_transport():
    session=getattr(_transport,'session',None)
    if session is not None:session.close()
    _transport.session=None


def transport_session():
    if not getattr(_transport,'persistent',True):return requests
    if getattr(_transport,'session',None) is None:
        session=requests.Session();session.trust_env=False
        session.mount('http://',requests.adapters.HTTPAdapter(pool_connections=1,pool_maxsize=1,max_retries=0))
        _transport.session=session
    return _transport.session


def transport_observation(observation):
    """Use exactly B601 preprocess_rgb before lossless transmission."""
    from PIL import Image
    prepared = {"proprio": observation["proprio"]}
    for name in ("primary_image", "wrist_image"):
        rgb = np.asarray(observation[name])
        prepared[name] = (rgb if rgb.shape == (224, 224, 3) else
                          np.asarray(Image.fromarray(rgb).resize((224,224), Image.Resampling.BICUBIC)))
    return prepared


def query(endpoint, observation, captured_at, *, resize_transport=True):
    request_id = uuid.uuid4().hex
    started = time.monotonic()
    steps=getattr(_transport,'steps',5)
    task = globals()["TASK"] if "TASK" in globals() else _get_profile()["task"]
    model_sha = globals()["MODEL_SHA"] if "MODEL_SHA" in globals() else _get_profile()["model_sha256"]
    body = encode_request(transport_observation(observation) if resize_transport else observation,
                          request_id, captured_at, task=task, steps=steps)
    body['adapter_version'] = ADAPTER_VERSION
    if getattr(_transport,'return_wam',False):
        body.update(return_wam=True,wam_steps=_transport.wam_steps)
    payload=json.dumps(body,separators=(',',':'),allow_nan=False).encode()
    headers={'Content-Type':'application/json'}
    if getattr(_transport,'compress',False):
        payload=gzip.compress(payload,compresslevel=1,mtime=0);headers['Content-Encoding']='gzip'
    prepared=time.monotonic()
    result,attempts = post_once(endpoint,payload,headers,request_id)
    actions = validate_response(result, request_id, model_sha, ADAPTER_VERSION)
    if (steps!=5 or 'denoising_steps' in result) and result.get('denoising_steps')!=steps:
        raise ValueError('Response denoising step count does not match the request')
    if body.get('return_wam'):
        from wam_video import validate_prediction
        validate_prediction(result.get('wam'),body['wam_steps'])
    result["client_seconds"] = time.monotonic()-started
    result['prepare_seconds']=prepared-started
    result['http_seconds']=time.monotonic()-prepared
    result['wire_bytes']=len(payload)
    result['communication_attempts']=attempts
    result['communication_retries']=attempts-1
    return actions, result


class ReadOnlyHardware:
    """Only register queries and camera reads; never Robot.connect/disconnect."""
    def __init__(self):
        import cv2
        from motorbridge import Controller
        from lerobot_robot_seeed_b601 import SeeedB601RSFollower, SeeedB601RSFollowerConfig
        from feedback import MotorTemperatureGuard

        class GuardedFollower(MotorTemperatureGuard, SeeedB601RSFollower):
            """Classify thermal faults without changing the shared SDK."""

        self.cameras = []
        can_channel = os.environ.get("B601_CAN_CHANNEL", "can0")
        robot_id = os.environ.get("B601_ROBOT_ID", "follower1")
        self.config = SeeedB601RSFollowerConfig(port=can_channel, can_adapter="socketcan", id=robot_id, cameras={})
        self.robot = GuardedFollower(self.config)
        self.robot.bus = Controller(channel=can_channel)
        try:
            self.robot._add_motors_to_bus()
            self.reopen_cameras()
            for _ in range(12):
                self.read_images()
        except BaseException as original:
            try:
                self.close()
            except Exception as cleanup:
                # The caller records str(exc), so notes alone would lose the
                # original camera failure in report.json.
                if isinstance(original, Exception):
                    raise RuntimeError(
                        f"Hardware initialization failed: {original}; "
                        f"initialization cleanup also failed: {cleanup}"
                    ) from original
                original.add_note(f"Initialization cleanup also failed: {cleanup}")
            raise

    def reopen_cameras(self):
        """Capture/open/release all remain in their respective owner threads."""
        from camera_streams import CameraStreams
        old=getattr(self,'camera_streams',None)
        if old is not None:old.close()
        self.camera_streams=CameraStreams((TOP,WRIST))

    def read_state(self):
        started = time.monotonic()
        angles = [math.degrees(self.robot.motors[name].robstride_get_param_f32(0x7019, 80)) for name in JOINTS]
        state = np.array(angles, dtype=np.float32)
        elapsed = time.monotonic()-started
        if elapsed > .12 or not np.isfinite(state).all():
            raise RuntimeError("Missing or late motor register feedback")
        return state, elapsed

    def read_images(self):
        images,skew,timing=self.camera_streams.pair()
        self.camera_pair_timing=timing
        return images,skew

    def observe(self):
        # Drain both camera queues together immediately before obtaining state.
        for _ in range(4):
            images, skew = self.read_images()
        state, feedback_seconds = self.read_state()
        return dict(primary_image=images[0], wrist_image=images[1], proprio=state), {
            "captured_at": time.time(), "camera_grab_skew_seconds": skew,
            "feedback_seconds": feedback_seconds, "state_source": "fresh_0x7019_physical_radians_to_degrees"}

    def close(self):
        camera_error=None
        if getattr(self,'camera_streams',None) is not None:
            try:self.camera_streams.close()
            except Exception as exc:camera_error=exc
        if self.robot.bus is not None:
            self.robot.bus.close_bus()
            for motor in self.robot.motors.values():
                motor.close()
            self.robot.bus.close()
            self.robot.bus = None
        if camera_error is not None:raise camera_error


def main():
    profile = _get_profile()
    model_sha = globals()["MODEL_SHA"] if "MODEL_SHA" in globals() else profile["model_sha256"]
    task = globals()["TASK"] if "TASK" in globals() else profile["task"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default=profile['endpoint'])
    parser.add_argument("--mode", choices=("replay", "observe"), required=True)
    parser.add_argument("--reference")
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    health = requests.get(args.endpoint+"/health", timeout=5)
    health.raise_for_status()
    meta = health.json()
    if meta["model_sha256"] != model_sha or meta.get('adapter_version', 'base') != ADAPTER_VERSION or meta.get('task') != task:
        raise RuntimeError("Wrong deployed model")
    configure_transport(persistent=True, compress=profile['compress_requests'], steps=profile['denoising_steps'])
    (output/"server.json").write_text(json.dumps(meta, indent=2))
    reports = []
    hardware = ReadOnlyHardware() if args.mode == "observe" else None
    try:
        reference = np.load(args.reference, allow_pickle=False) if args.mode == "replay" else None
        for i in range(args.count):
            if reference is not None:
                obs = {k: reference[k] for k in ("primary_image", "wrist_image", "proprio")}
                capture = {"captured_at": time.time(), "source": "dataset_replay_no_hardware"}
            else:
                obs, capture = hardware.observe()
            actions, response = query(args.endpoint, obs, capture["captured_at"])
            np.savez(output/f"observation_{i:03d}.npz", **obs, actions=actions)
            report = {**capture, **response, "proprio": obs["proprio"].tolist()}
            if reference is not None:
                report["max_abs_error_reference"] = float(np.max(np.abs(actions-reference["actions"])))
                np.testing.assert_allclose(actions, reference["actions"], atol=1e-5, rtol=1e-5)
            else:
                directions = np.array([hardware.config.joint_directions[k] for k in JOINTS])
                limits = np.array([hardware.config.joint_limits[k] for k in JOINTS])
                physical = actions*directions
                report["physical_first_action"] = physical[0].tolist()
                report["first_action_delta_physical"] = (physical[0]-obs["proprio"]).tolist()
                report["physical_limit_violations"] = ((physical < limits[:, 0]) | (physical > limits[:, 1])).sum(axis=0).tolist()
            reports.append(report)
            print(json.dumps({k:v for k,v in report.items() if k != "actions"}), flush=True)
    finally:
        close_transport()
        if hardware:
            hardware.close()
        (output/"report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
