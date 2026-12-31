"""Self-contained RAP v3 adapter driving ReBot B601-RS hardware directly in-process.

Follows the exact MotionBackend / StateBackend / EnvBackend interface used by
rap.adapters.mock, rap.adapters.desktop, and rap.adapters.robodojo.
"""
from __future__ import annotations

import base64
import hashlib
import io
import math
import threading
import time
from typing import Any

from PIL import Image

from rap.adapters.arm_home import home_duration
from rap.model import ActionContext, ActionFailed, capability_key, struct
from rap.protocol import rap_pb2 as pb

from .constants import (
    ADAPTER_NAME,
    ARM_INSTANCE,
    ARMS,
    B601_ARM_NAME,
    CLOCK_ID,
    DEFAULT_CAMERAS,
    DEFAULT_CONTROL_HZ,
    DEFAULT_HOME_DURATION_S,
    EEF_FRAME,
    GRIPPER_INSTANCE,
    GRIPPER_MAX_DEG,
    GRIPPER_TOLERANCE,
    HOME_JOINTS_RAD,
    JOINT_COUNT,
    JOINT_NAMES,
    REFERENCE_FRAME,
    ROBOT_INSTANCE,
    camera_instance_id,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from .profiles import b601_capabilities, b601_devices
from .backend import B601BackendError, B601LocalBackend


def _validate_finite_list(values: Any, expected_len: int, label: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != expected_len:
        raise ValueError(f"{label} must have length {expected_len}")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{label} must contain finite numbers")
        out.append(float(v))
    return out


def _validate_gripper(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("gripper must be a finite number in [0, 1]")
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"gripper opening {v} out of range [0, 1]")
    return v


class RebotB601Adapter:
    """Self-contained single-arm B601-RS RAP v3 adapter driving B601LocalBackend in-process."""

    # Local B601LocalBackend.capture() returns all requested cameras plus joint/EEF/gripper
    # state in a single unified snapshot. Advertising snapshot_read=True lets Cerebellum's
    # SnapshotReads coalesce multi-camera and state reads into one RPC with shared timing,
    # avoiding sequential USB contention and inter-camera timestamp skew.
    environment_state_semantics: dict[str, Any] = {
        "snapshot_read": True,
    }

    def __init__(
        self,
        transport: B601LocalBackend,
        *,
        allow_motion: bool = False,
        fresh_state_max_age_s: float = 0.25,
        include_env: bool = True,
    ) -> None:
        self.transport = transport
        self.allow_motion = bool(allow_motion)
        self.fresh_state_max_age_s = float(fresh_state_max_age_s)
        self.include_env = bool(include_env)
        self._lock = threading.RLock()
        self.stops = 0
        self.executions = 0
        self._last_snapshot: dict[str, Any] | None = None
        self._last_capture_mono: float = 0.0
        self._last_capture_ts_ns: int = 0
        self._last_capture_ts_source: str = "read"
        self._last_capture_cameras: set[str] = set()
        self._last_capture_images: dict[str, bytes] = {}
        self._episode_done: bool = False
        self._episode_id: str = ""
        self._reset_seq: int = 0
        self._episode_step_base: int = 0
        self._executed_action_id: str | None = None

        info = self.transport.refresh_info()
        env_desc = info.get("environment") or {}
        env_meta = env_desc.get("metadata") or {}
        self.physical_hardware = bool(env_meta.get("physical_hardware", True))
        self.upstream_motion_enabled = bool(env_meta.get("motion_enabled", False))
        self.control_hz = float(env_desc.get("control_frequency_hz") or DEFAULT_CONTROL_HZ)
        self.task_text = str(info.get("task") or "")
        self.task_id = str(env_meta.get("task_id") or "rebot-b601")
        self._base_episode_id = str(info.get("episode_id") or f"b601-{int(time.time())}")
        self._episode_id = self._base_episode_id

        cam_descs = env_desc.get("cameras") or []
        if cam_descs:
            self.camera_names = tuple(str(c["name"]) for c in cam_descs)
            camera_roles = {str(c["name"]): str(c.get("role") or "workspace") for c in cam_descs}
        else:
            self.camera_names = DEFAULT_CAMERAS
            camera_roles = {}
        self.camera_instances = {camera_instance_id(name): name for name in self.camera_names}

        self.devices = b601_devices(self.camera_names)
        self.capabilities = b601_capabilities(
            self.camera_names,
            control_hz=self.control_hz,
            physical_hardware=self.physical_hardware,
            motion_enabled=(self.allow_motion and self.upstream_motion_enabled),
            camera_roles=camera_roles,
        )

    def _compile(self, targets: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
        if not targets:
            raise ValueError("expected at least one target")
        if len(targets) != 1:
            raise ValueError(f"B601-RS single-arm station executes one target per batch; got {len(targets)}")
        t = targets[0]
        inst = t["instance_id"]
        cap = t["capability"]
        action = dict(t.get("action") or {})

        if inst == ROBOT_INSTANCE and cap == "stop":
            return "stop", action

        if cap == "return_home" and inst in (ARM_INSTANCE, ROBOT_INSTANCE):
            if inst == ARM_INSTANCE:
                home_duration(targets, ARMS, DEFAULT_HOME_DURATION_S, independent=True, grippers=ARMS)
            gripper_completion = action.get("gripper_completion", "hold")
            if gripper_completion not in ("hold", "close"):
                raise ValueError(f"unsupported gripper_completion: {gripper_completion}")
            return "return_home", {"gripper_completion": gripper_completion}

        if inst == ARM_INSTANCE and cap == "move_joints":
            positions = _validate_finite_list(action.get("positions"), JOINT_COUNT, "positions")
            gripper = _validate_gripper(action["gripper"]) if "gripper" in action and action["gripper"] is not None else None
            return "move_joints", {"positions": positions, "gripper": gripper}

        if inst == ARM_INSTANCE and cap == "move_eef":
            pose = _validate_finite_list(action.get("target_pose"), 7, "target_pose")
            cmd_frame = action.get("cmd_frame")
            if cmd_frame and cmd_frame != REFERENCE_FRAME:
                raise ValueError(f"unsupported cmd_frame {cmd_frame!r}; expected {REFERENCE_FRAME!r}")
            mode = action.get("mode")
            if mode and mode not in ("wholepath", "pose"):
                raise ValueError(f"unsupported mode {mode!r}; expected 'wholepath' or 'pose'")
            pos = pose[:3]
            quat_wxyz = xyzw_to_wxyz(pose[3:7])
            gripper = _validate_gripper(action["gripper"]) if "gripper" in action and action["gripper"] is not None else None
            return "move_eef", {"position": pos, "quaternion_wxyz": quat_wxyz, "gripper": gripper}

        if inst == GRIPPER_INSTANCE and cap == "move_joints":
            positions = _validate_finite_list(action.get("positions"), 1, "positions")
            opening = _validate_gripper(positions[0])
            return "gripper", {"opening": opening}

        raise ValueError(f"unsupported target: {inst}.{cap}")

    def validate(self, targets: list[dict[str, Any]]) -> None:
        self._compile(targets)

    def plan(self, targets: list[dict[str, Any]], expected_episode_id: str = "") -> dict[str, Any]:
        """Dry-run plan_only preflight matching rap.management.install() contract (zero motion)."""
        with self._lock:
            max_steps = int(getattr(self.transport.cfg.motion, "max_steps", 0) or 0)
            cur_steps = self._current_steps_locked()
            remaining = max(0, max_steps - cur_steps) if max_steps > 0 else None
            if expected_episode_id and expected_episode_id != self._episode_id:
                return {
                    "ok": False,
                    "reason": f"episode_mismatch: expected {expected_episode_id!r}, active {self._episode_id!r}",
                    "episode_id": self._episode_id,
                    "required_steps": 0,
                    "remaining_steps": remaining,
                }
            try:
                kind, spec = self._compile(targets)
            except ValueError as exc:
                return {
                    "ok": False,
                    "reason": str(exc),
                    "episode_id": self._episode_id,
                    "required_steps": 0,
                    "remaining_steps": remaining,
                }
            arm_state, _ = self._current_arm_and_version()
            cur_gripper = min(max(float(arm_state.get("gripper_command", arm_state.get("gripper", 0.0))), 0.0), 1.0)
            if kind == "move_eef":
                target_gripper = cur_gripper if spec["gripper"] is None else spec["gripper"]
                prev = self.transport.preview_path(
                    spec["position"],
                    spec["quaternion_wxyz"],
                    gripper=target_gripper,
                    max_segments=24,
                    segment_m=0.05,
                )
                return {
                    "ok": bool(prev["ok"]),
                    "reason": str(prev.get("reason") or ""),
                    "episode_id": self._episode_id,
                    "required_steps": 1 if prev["ok"] else 0,
                    "planned_waypoints": int(prev.get("planned_waypoints") or 0),
                    "remaining_steps": remaining,
                    "planned_arrival": {
                        "within_tolerance": bool(prev["ok"]),
                        "position_error_m": prev.get("pos_error_m"),
                        "orientation_error_rad": prev.get("rot_error_rad"),
                        "position_tolerance_m": prev.get("position_tolerance_m"),
                        "orientation_tolerance_rad": prev.get("orientation_tolerance_rad"),
                    },
                    **({"failed_waypoint": prev["failed_waypoint"]} if "failed_waypoint" in prev else {}),
                    **({"details": prev["details"]} if "details" in prev else {}),
                }
            if kind == "move_joints":
                target_gripper = cur_gripper if spec["gripper"] is None else spec["gripper"]
                prev = self.transport.preview_joints(spec["positions"], target_gripper)
                return {
                    "ok": bool(prev["ok"]),
                    "reason": str(prev.get("reason") or ""),
                    "episode_id": self._episode_id,
                    "required_steps": 1 if prev["ok"] else 0,
                    "remaining_steps": remaining,
                }
            return {
                "ok": True,
                "reason": "",
                "episode_id": self._episode_id,
                "required_steps": 1,
                "remaining_steps": remaining,
            }

    def _current_arm_and_version(self) -> tuple[dict[str, Any], int]:
        try:
            snap = self.transport.latest_snapshot()
        except B601BackendError:
            snap = self.transport.capture(cameras=[self.camera_names[0]], high_resolution=False)
        self._last_snapshot = snap
        state = snap.get("state") or {}
        arms = state.get("arms") or {}
        arm = arms.get(B601_ARM_NAME)
        if not isinstance(arm, dict):
            raise ActionFailed(f"B601 state missing arm {B601_ARM_NAME!r}", {"completion": "failed", "reason": "missing_arm_state"})
        version = int(snap.get("source_current_state_version", state.get("state_version", 0)))
        return arm, version

    def execute(self, targets: list[dict[str, Any]], context: ActionContext) -> dict[str, Any]:
        context.checkpoint()
        self._executed_action_id = None
        kind, spec = self._compile(targets)
        if kind == "stop":
            self.stop(str(spec.get("reason") or "rap_stop"))
            return {"completion": "accepted", "stopped": True}

        if not self.allow_motion:
            raise ActionFailed("B601 RAP adapter is in read-only (--probe) mode; pass --allow-motion to enable writes", {"completion": "failed", "reason": "read_only_mode"})
        if not self.upstream_motion_enabled:
            raise ActionFailed("B601 backend was not started with --allow-motion --operator-authorized", {"completion": "failed", "reason": "upstream_motion_disabled"})

        with self._lock:
            context.checkpoint()
            arm_state, state_version = self._current_arm_and_version()
            cur_gripper = float(arm_state.get("gripper_command", arm_state.get("gripper", 0.0)))
            cur_gripper = min(max(cur_gripper, 0.0), 1.0)

            if kind == "move_joints":
                target_gripper = cur_gripper if spec["gripper"] is None else spec["gripper"]
                command = {
                    "kind": "joints",
                    "arms": {B601_ARM_NAME: {"joints": spec["positions"], "gripper": target_gripper}},
                }
            elif kind == "move_eef":
                target_gripper = cur_gripper if spec["gripper"] is None else spec["gripper"]
                command = {
                    "kind": "path",
                    "arms": {
                        B601_ARM_NAME: {
                            "pose": {"position": spec["position"], "quaternion": spec["quaternion_wxyz"]},
                            "gripper": target_gripper,
                        }
                    },
                    "max_segments": 24,
                    "segment_m": 0.05,
                }
            elif kind == "gripper":
                target_gripper = float(spec["opening"])
                cur_joints = [float(v) for v in arm_state["joints"]]
                command = {
                    "kind": "joints",
                    "arms": {B601_ARM_NAME: {"joints": cur_joints, "gripper": target_gripper}},
                }
            elif kind == "return_home":
                context.checkpoint()
                try:
                    reply = self.transport.return_home(gripper_completion=spec["gripper_completion"])
                except B601BackendError as exc:
                    raise ActionFailed(f"B601 return_home failed ({exc.code}): {exc}", {"completion": "failed", "reason": exc.code}) from exc
                self.executions += 1
                if isinstance(reply.get("snapshot"), dict):
                    self._last_snapshot = reply["snapshot"]
                self._last_capture_mono = 0.0
                self._last_capture_ts_ns = 0
                self._last_capture_cameras = set()
                self._last_capture_images = {}
                feedback = dict(reply.get("feedback") or {})
                if feedback.get("accepted", True) is False:
                    reason = feedback.get("reason") or "return_home_failed"
                    self._executed_action_id = context.action_id
                    raise ActionFailed(f"B601 rejected return_home: {reason}", {"completion": "failed", "reason": str(reason), "feedback": {ARM_INSTANCE: {"arm_reached": False, "reached": False, "diagnostics": feedback}}})
                self._executed_action_id = context.action_id
                post_snap = reply.get("snapshot") if isinstance(reply.get("snapshot"), dict) else (self._last_snapshot or {})
                post_arm = ((post_snap.get("state") or {}).get("arms") or {}).get(B601_ARM_NAME) or {}
                post_pose_d = post_arm.get("control_pose") or {}
                post_pos = [float(v) for v in post_pose_d.get("position", [0.0, 0.0, 0.0])]
                post_quat = wxyz_to_xyzw(post_pose_d.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
                post_gripper = float(post_arm.get("gripper", 0.0))
                post_gripper_cmd = float(post_arm.get("gripper_command", post_gripper))
                gripper_err = abs(post_gripper - post_gripper_cmd)
                return {
                    "completion": "target_reached",
                    "executed_steps": 1,
                    "episode_id": self._episode_id,
                    "done": bool(self._episode_done),
                    "feedback": {
                        ARM_INSTANCE: {
                            "arm_reached": True,
                            "reached": True,
                            "gripper_reached": bool(gripper_err <= GRIPPER_TOLERANCE),
                            "measured": {
                                "end_pose": post_pos + post_quat,
                                "tcp_pose": post_pos + post_quat,
                                "tcp_reference": REFERENCE_FRAME,
                                "joints_pos": [float(v) for v in post_arm.get("joints", [0.0] * JOINT_COUNT)],
                                "gripper": post_gripper,
                                "gripper_command": post_gripper_cmd,
                                "gripper_error": round(gripper_err, 5),
                            },
                            "diagnostics": feedback,
                        }
                    },
                }
            else:
                raise ActionFailed(f"unhandled action kind: {kind}", {"completion": "failed", "reason": "unhandled_action"})

            context.checkpoint()
            try:
                reply = self.transport.step(
                    command,
                    expected_state_version=state_version,
                    capture_observation=True,
                )
            except B601BackendError as exc:
                raise ActionFailed(f"B601 step failed ({exc.code}): {exc}", {"completion": "failed", "reason": exc.code}) from exc

            self.executions += 1
            # Never reuse a pre-write cached frame across a write boundary.
            if isinstance(reply.get("snapshot"), dict):
                self._last_snapshot = reply["snapshot"]
            self._last_capture_mono = 0.0
            self._last_capture_ts_ns = 0
            self._last_capture_cameras = set()
            self._last_capture_images = {}

            feedback = dict(reply.get("feedback") or {})
            accepted = feedback.get("accepted", True)
            if accepted is False:
                reason = feedback.get("planning_error") or feedback.get("reason") or "rejected_by_b601"
                is_prepare = feedback.get("reason") == "planning_rejected"
                if not is_prepare:
                    self._executed_action_id = context.action_id
                raise ActionFailed(
                    f"B601 rejected {kind}: {reason}",
                    {
                        "completion": "not_executed" if is_prepare else "failed",
                        "failed_stage": "prepare" if is_prepare else "execution",
                        "executed_steps": 0 if is_prepare else int(feedback.get("ticks") or 0),
                        "episode_id": self._episode_id,
                        "reason": str(reason),
                        "planning": feedback if is_prepare else {},
                        "feedback": {
                            ARM_INSTANCE: {
                                "arm_reached": False,
                                "reached": False,
                                "diagnostics": feedback,
                            }
                        },
                    },
                )
            self._executed_action_id = context.action_id

            post_snap = reply.get("snapshot") if isinstance(reply.get("snapshot"), dict) else (self._last_snapshot or {})
            post_arm = ((post_snap.get("state") or {}).get("arms") or {}).get(B601_ARM_NAME) or {}
            post_pose_d = post_arm.get("control_pose") or {}
            post_pos = [float(v) for v in post_pose_d.get("position", [0.0, 0.0, 0.0])]
            post_quat = wxyz_to_xyzw(post_pose_d.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
            post_gripper = float(post_arm.get("gripper", 0.0))
            post_gripper_cmd = float(post_arm.get("gripper_command", target_gripper))
            gripper_err = abs(post_gripper - post_gripper_cmd)
            gripper_reached = bool(gripper_err <= GRIPPER_TOLERANCE)
            measured_arm: dict[str, Any] = {
                "end_pose": post_pos + post_quat,
                "tcp_pose": post_pos + post_quat,
                "tcp_reference": REFERENCE_FRAME,
                "joints_pos": [float(v) for v in post_arm.get("joints", [0.0] * JOINT_COUNT)],
                "gripper": post_gripper,
                "gripper_command": post_gripper_cmd,
                "gripper_error": round(gripper_err, 5),
            }
            arm_fb: dict[str, Any] = {
                "arm_reached": True,
                "reached": True,
                "gripper_reached": gripper_reached,
                "measured": measured_arm,
                "diagnostics": feedback,
            }
            result: dict[str, Any] = {
                "completion": "target_reached",
                "executed_steps": 1,
                "episode_id": self._episode_id,
                "done": bool(self._episode_done),
                "feedback": {ARM_INSTANCE: arm_fb},
            }
            if kind == "move_eef":
                result["ik_success"] = True
                if isinstance(feedback.get("max_ik_pos_error_m"), (int, float)):
                    result["endpoint_position_error_m"] = float(feedback["max_ik_pos_error_m"])
                if isinstance(feedback.get("max_ik_rot_error_rad"), (int, float)):
                    result["endpoint_rotation_error_rad"] = float(feedback["max_ik_rot_error_rad"])
            return result

    def finish_action(self, context: ActionContext) -> dict[str, Any]:
        """Return post-action terminal keyframes matching RAP v3 recording/visual_result contract.

        Never runs on rejected pre-motion actions (failed_stage='prepare'), and never turns
        completed motion into a retryable failure if camera capture fails.
        """
        if self._executed_action_id != context.action_id:
            return {}
        self._executed_action_id = None
        if not self.camera_names:
            return {}
        try:
            with self._lock:
                snap = self.transport.capture(cameras=list(self.camera_names), high_resolution=True)
                now_mono = time.monotonic()
                ts_ns = int(float(snap["captured_at"]) * 1_000_000_000) if snap.get("captured_at") is not None else time.time_ns()
                raw_images = self._fetch_snapshot_images(snap, list(self.camera_names))
                self._last_snapshot = snap
                self._last_capture_mono = now_mono
                self._last_capture_ts_ns = ts_ns
                self._last_capture_ts_source = "device" if snap.get("captured_at") is not None else "read"
                self._last_capture_cameras = set(self.camera_names)
                self._last_capture_images = dict(raw_images)

            files: list[dict[str, Any]] = []
            keyframes: list[dict[str, Any]] = []
            for cam in self.camera_names:
                cam_id = camera_instance_id(cam)
                png_bytes = raw_images[cam]
                with Image.open(io.BytesIO(png_bytes)) as img:
                    img = img.convert("RGB")
                    nat_w, nat_h = img.size
                    if nat_w > 480:
                        img = img.resize((480, round(nat_h * 480 / nat_w)))
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=75)
                jpg = buf.getvalue()
                files.append({"camera": cam_id, "frames": 1})
                keyframes.append({
                    "camera": cam_id,
                    "frame_index": 0,
                    "time_s": 0.0,
                    "sample_phase": "post_action",
                    "native_width": nat_w,
                    "native_height": nat_h,
                    "mime_type": "image/jpeg",
                    "sha256": hashlib.sha256(jpg).hexdigest(),
                    "data_base64": base64.b64encode(jpg).decode("ascii"),
                })

            return {
                "recording": {
                    "recording_id": f"b601-{context.action_id[:12]}",
                    "action_id": context.action_id,
                    "episode_id": self._episode_id,
                    "status": "saved",
                    "error": "",
                    "fps": 1.0,
                    "timebase": "wall",
                    "storage": "rap_server",
                    "files": files,
                    "keyframes": keyframes,
                    "keyframe_error": "",
                }
            }
        except Exception as exc:
            return {
                "recording": {
                    "recording_id": f"b601-{context.action_id[:12]}",
                    "action_id": context.action_id,
                    "episode_id": self._episode_id,
                    "status": "failed",
                    "error": str(exc),
                    "fps": 1.0,
                    "timebase": "wall",
                    "storage": "rap_server",
                    "files": [],
                    "keyframes": [],
                    "keyframe_error": str(exc),
                }
            }

    def stop(self, reason: str) -> None:
        with self._lock:
            self.stops += 1
            self.transport.stop(reason)

    def _fetch_snapshot_images(self, snap: dict[str, Any], camera_names: list[str]) -> dict[str, bytes]:
        raw_images = snap.get("images") or {}
        images: dict[str, bytes] = {}
        for cam_name in camera_names:
            data = raw_images.get(cam_name)
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise RuntimeError(f"B601 snapshot missing RGB PNG bytes for camera {cam_name!r}")
            images[cam_name] = bytes(data)
        return images

    def _acquire_snapshot_locked(self, camera_names: list[str]) -> tuple[dict[str, Any], int, str, dict[str, bytes]]:
        """Acquire or reuse a fresh snapshot + PNG bytes atomically under self._lock.

        Keeping capture, artifact fetch, and timestamp stamping together guarantees
        zero inter-camera timestamp skew and prevents a concurrent reader from seeing
        a newly captured snapshot paired with a stale previous timestamp.
        """
        now_mono = time.monotonic()
        req_set = set(camera_names)
        if (
            self._last_snapshot is not None
            and self._last_capture_ts_ns > 0
            and (now_mono - self._last_capture_mono) <= self.fresh_state_max_age_s
            and req_set.issubset(self._last_capture_cameras)
            and req_set.issubset(self._last_capture_images.keys())
        ):
            return (
                self._last_snapshot,
                self._last_capture_ts_ns,
                self._last_capture_ts_source,
                dict(self._last_capture_images),
            )

        snap = None
        if not camera_names:
            try:
                candidate = self.transport.latest_snapshot()
                captured_at = float(candidate.get("captured_at") or 0.0)
                if 0.0 <= (time.time() - captured_at) <= self.fresh_state_max_age_s:
                    snap = candidate
                    ts_ns = int(captured_at * 1_000_000_000)
                    ts_source = "hardware" if self.physical_hardware else "simulated"
                    self._last_snapshot = snap
                    self._last_capture_mono = time.monotonic()
                    self._last_capture_ts_ns = ts_ns
                    self._last_capture_ts_source = ts_source
                    self._last_capture_cameras = set()
                    self._last_capture_images = {}
                    return snap, ts_ns, ts_source, {}
            except B601BackendError:
                snap = None

        capture_cams = list(self.camera_names) if camera_names else [self.camera_names[0]]
        snap = self.transport.capture(cameras=capture_cams, high_resolution=bool(camera_names))
        images_to_fetch = list(capture_cams) if camera_names else []
        images = self._fetch_snapshot_images(snap, images_to_fetch) if images_to_fetch else {}
        ts_ns = time.time_ns()
        ts_source = "read" if self.physical_hardware else "simulated"

        self._last_snapshot = snap
        self._last_capture_mono = time.monotonic()
        self._last_capture_ts_ns = ts_ns
        self._last_capture_ts_source = ts_source
        self._last_capture_cameras = set(images.keys())
        self._last_capture_images = images
        return snap, ts_ns, ts_source, dict(images)

    def read(self, targets: list[pb.TargetRef]) -> list[pb.Sample]:
        req_cameras = sorted({
            self.camera_instances[t.instance_id]
            for t in targets
            if t.instance_id in self.camera_instances and t.capability == "rgb"
        })
        with self._lock:
            snap, ts_ns, ts_source, fetched_images = self._acquire_snapshot_locked(req_cameras)

        state = snap.get("state") or {}
        arms = state.get("arms") or {}
        arm = arms.get(B601_ARM_NAME)
        if not isinstance(arm, dict):
            raise RuntimeError(f"B601 snapshot missing arm {B601_ARM_NAME!r}")

        pose = arm.get("control_pose") or {}
        pos = [float(v) for v in pose.get("position", [0.0, 0.0, 0.0])]
        quat_xyzw = wxyz_to_xyzw(pose.get("quaternion", [1.0, 0.0, 0.0, 0.0]))
        end_pose = pos + quat_xyzw
        joints = [float(v) for v in arm.get("joints", [0.0] * JOINT_COUNT)]
        gripper = float(arm.get("gripper", 0.0))
        gripper_cmd = float(arm.get("gripper_command", gripper))
        arm_meta = arm.get("metadata") or {}
        phys_deg = arm_meta.get("physical_motor_deg")
        native_gripper_deg = float(phys_deg[6]) if isinstance(phys_deg, list) and len(phys_deg) >= 7 else gripper * GRIPPER_MAX_DEG

        samples: list[pb.Sample] = []
        for target in targets:
            sample = pb.Sample(
                target=target,
                timestamp_unix_ns=ts_ns,
                clock_id=CLOCK_ID,
                timestamp_source=ts_source,
            )
            if target.instance_id == ARM_INSTANCE and target.capability == "state":
                sample.frame_id = REFERENCE_FRAME
                arm_payload = {
                    "end_pose": end_pose,
                    "eef_pose": end_pose,
                    "tcp_pose": end_pose,
                    "tcp_reference": REFERENCE_FRAME,
                    "joints_pos": joints,
                    "joint_names": list(JOINT_NAMES),
                    "gripper": gripper,
                    "gripper_command": gripper_cmd,
                    "gripper_native": native_gripper_deg,
                    "gripper_native_unit": "deg",
                    "temperature_max_c": float(arm_meta.get("temperature_max_c", 0.0)),
                    "reference_frame": REFERENCE_FRAME,
                    "eef_frame": EEF_FRAME,
                    "tcp_frame": EEF_FRAME,
                }
                sample.values.CopyFrom(struct(arm_payload))
            elif target.instance_id == GRIPPER_INSTANCE and target.capability == "state":
                sample.frame_id = EEF_FRAME
                hand_payload = {
                    "position": gripper,
                    "commanded_position": gripper_cmd,
                    "native_position": native_gripper_deg,
                    "native_position_unit": "deg",
                    "out_of_range": not (0.0 <= gripper <= 1.0),
                    "joint_names": ["gripper"],
                    "positions": [gripper],
                }
                sample.values.CopyFrom(struct(hand_payload))
            elif target.instance_id in self.camera_instances and target.capability == "rgb":
                cam_name = self.camera_instances[target.instance_id]
                sample.frame_id = target.instance_id
                sample.encoding = "png"
                sample.data = fetched_images[cam_name]
            else:
                raise ValueError(f"unsupported read target: {target.instance_id}.{target.capability}")
            samples.append(sample)
        return samples

    def status(self) -> dict[str, tuple[str, str]]:
        try:
            info = self.transport.refresh_info()
            lifecycle = str(info.get("lifecycle") or "active")
            if lifecycle in ("failed", "finished"):
                state = ("unavailable", f"B601 episode lifecycle={lifecycle}")
            else:
                state = ("available", "")
        except Exception as exc:  # noqa: BLE001
            state = ("unavailable", str(exc))
        return {capability_key(cap): state for cap in self.capabilities}

    def describe_env(self) -> dict[str, Any]:
        return {
            "backend": ADAPTER_NAME,
            "verification": "human_operator" if self.physical_hardware else "simulated",
            "tasks": [self.task_id],
            "instruction": self.task_text,
            "physical_hardware": self.physical_hardware,
            "camera_calibration": "none (pure RGB; use object_segment / visual servoing instead of 3D robot_localize)",
            "motion_enabled": self.allow_motion and self.upstream_motion_enabled,
            "supports_agent_finish": True,
            "score_source": "human_operator_judgment" if self.physical_hardware else "b601_fake_backend",
            "step_unit": "b601_primitive_step",
            "reset_semantics": (
                "Logical episode boundary only; never moves physical B601-RS motors automatically. "
                "Use arm.right.return_home and reset workspace manually between physical trials."
            ),
            "reset_options": {"type": "object", "additionalProperties": False},
        }

    def _current_steps_locked(self) -> int:
        snap = self._last_snapshot or {}
        st = snap.get("state") or {}
        raw = int(st.get("native_steps") or self.executions)
        return max(0, raw - self._episode_step_base)

    def get_env_state(self, include_score: bool = False) -> dict[str, Any]:
        with self._lock:
            info = self.transport.info
            snap = self._last_snapshot or {}
            st = snap.get("state") or {}
            lifecycle = str(info.get("lifecycle") or "active")
            ready = lifecycle not in ("failed", "finished")
            error_msg = "" if ready else f"B601 episode lifecycle={lifecycle}"
            ep_id = self._episode_id or str(info.get("episode_id") or "")
            done = bool(self._episode_done or st.get("ended") or False)
            steps = self._current_steps_locked()
            out: dict[str, Any] = {
                "episode_id": ep_id,
                "ready": ready,
                "valid": ready,
                "error": error_msg,
                "task": self.task_id,
                "instruction": self.task_text,
                "steps": steps,
                "state_version": int(st.get("state_version") or 0),
                "done": done,
                "terminated": done,
                "truncated": False,
                "success": False,
            }
            if include_score:
                out["score"] = {
                    "episode_id": ep_id,
                    "steps": steps,
                    "valid": ready,
                    "score": 0.0,
                    "benchmark_score": 0.0,
                    "success": False,
                    "done": done,
                    "terminal": done,
                    "final_checks_applied": done,
                    "verification": "human_operator" if self.physical_hardware else "simulated",
                    "source": "human_operator_judgment" if self.physical_hardware else "b601_fake_backend",
                }
            return out

    def finalize_episode(self, expected_episode_id: str) -> dict[str, Any]:
        with self._lock:
            ep_id = self._episode_id or str(self.transport.info.get("episode_id") or "")
            if expected_episode_id and expected_episode_id != ep_id:
                raise ValueError(f"expected_episode_id {expected_episode_id!r} != current {ep_id!r}")
            self._episode_done = True
            return self.get_env_state(include_score=True)

    def reset_env(self, *, seed=None, task="", expected_episode_id="", options=None) -> dict[str, Any]:
        if options:
            raise ValueError("B601-RS adapter does not accept reset options")
        if task and task != self.task_id:
            raise ValueError(f"unsupported task {task!r}; loaded task is {self.task_id!r}")
        with self._lock:
            if expected_episode_id and expected_episode_id != self._episode_id:
                raise ValueError(f"expected_episode_id {expected_episode_id!r} != current {self._episode_id!r}")
            snap = self._last_snapshot or {}
            st = snap.get("state") or {}
            self._episode_step_base = int(st.get("native_steps") or self.executions)
            self._reset_seq += 1
            self._episode_id = f"{self._base_episode_id}-ep{self._reset_seq}"
            self._episode_done = False
            return self.get_env_state()


    def install_controls(self, io) -> None:
        """Register environment.finalize via rap-runtime's native install_controls hook."""
        import asyncio
        import grpc
        from rap.contracts import environment_state, object_schema
        from rap.io import Binding
        from rap.model import RapError, dictionary

        if ("environment", "finalize") in getattr(io, "bindings", {}):
            return

        runtime = io.runtime

        async def finalize(targets, status):
            value = dictionary(targets[0].values)
            expected = value.get("expected_episode_id", "")
            if not expected:
                raise RapError(grpc.StatusCode.INVALID_ARGUMENT, "expected_episode_id is required")
            if (
                runtime.active
                or runtime.stopping
                or runtime.closing
                or runtime.env_busy
                or (runtime.recording_task and not runtime.recording_task.done())
            ):
                raise RapError(grpc.StatusCode.RESOURCE_EXHAUSTED, "robot/environment control is busy")
            runtime.env_busy = True
            try:
                return await asyncio.to_thread(self.finalize_episode, expected)
            except (ValueError, KeyError) as exc:
                raise RapError(grpc.StatusCode.INVALID_ARGUMENT, str(exc)) from exc
            finally:
                runtime.env_busy = False

        cap = pb.Capability(
            instance_id="environment",
            capability="finalize",
            access="write",
            kind="service",
            summary="environment finalize",
            input=struct(
                object_schema(
                    {"expected_episode_id": {"type": "string", "minLength": 1}},
                    ["expected_episode_id"],
                )
            ),
            read_options=struct(object_schema()),
            output=struct(environment_state()),
            semantics=struct(
                {
                    "interaction": "request_reply",
                    "admission": "existing Runtime guards; control requests must reach active operations",
                    "disconnect": "continues to completion; retry same request_id for the original result",
                }
            ),
        )
        io.add(Binding(cap, write=finalize, unary=True, detached=True))

    def close(self) -> None:
        self.transport.close()
