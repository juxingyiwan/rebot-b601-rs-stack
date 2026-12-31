#!/usr/bin/env python3
"""Live AprilTag camera alignment, with a local-network browser interface."""
import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import glob
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time
from urllib.parse import urlparse
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file
from waitress import create_server
from calibration import Calibrator
from restoration import EnvironmentRestore
from reference_history import save_with_history
from marker_region import MarkerRegion
from tag_comparison import compare_corners, draw_comparison
from pair_image_reference import IMAGE_MIN_EDGE_PX, PairImageReference, scaled_min_edge_px, validate_pair
from image_snapshots import save_images, snapshot_file
from pose import atomic_json, estimate, from_rpy, intrinsics, inverse, mean_transform, object_points, pose_error, rotation_degrees, rpy_degrees

ROOT = Path(__file__).resolve().parent
RESOLUTION_PRESETS = [[640, 480], [1280, 720], [1920, 1080], [960, 540], [800, 600]]


def validate_resolution(width, height):
    """Validate pixel width/height as safe positive integers within camera limits."""
    err = '分辨率宽高须为有效整数（宽 160–7680，高 120–4320）'
    parsed = []
    for value in (width, height):
        if isinstance(value, bool):
            raise ValueError(err)
        if isinstance(value, int):
            num = value
        elif isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError(err)
            num = int(value)
        elif isinstance(value, str):
            raw = value.strip()
            if not raw:
                raise ValueError(err)
            try:
                num = int(raw, 10)
            except ValueError:
                try:
                    flt = float(raw)
                except ValueError:
                    raise ValueError(err)
                if not math.isfinite(flt) or not flt.is_integer():
                    raise ValueError(err)
                num = int(flt)
        else:
            raise ValueError(err)
        parsed.append(num)
    w, h = parsed
    if not (160 <= w <= 7680 and 120 <= h <= 4320):
        raise ValueError(err)
    return [w, h]


def list_cameras():
    paths = sorted(glob.glob('/dev/v4l/by-id/*-video-index0'))
    if not paths:
        paths = sorted(glob.glob('/dev/video*'))
    return [{'source': p, 'device': str(Path(p).resolve()), 'name': Path(p).name.replace('usb-', '').replace('-video-index0', '')} for p in paths]


def canonical_source(source):
    source = '/dev/video' + source if str(source).isdigit() else str(source)
    for cam in list_cameras():
        if str(Path(source).resolve()) == cam['device']:
            return cam['source']
    return source


def camera_key(source):
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Tracker:
    def __init__(self, args):
        self.args = args
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.capture_enabled = threading.Event()
        if not args.start_paused:
            self.capture_enabled.set()
        self.capture_open = False
        self.source = canonical_source(args.camera)
        self.requested_source = self.source
        self.resolution = validate_resolution(args.width, args.height)
        self.requested_resolution = list(self.resolution)
        self.data = Path(args.data_dir).resolve()
        self.restoration = EnvironmentRestore(self.data, args.environment_layout)
        self.custom_calibration = {self.source: Path(args.calibration).resolve()} if args.calibration else {}
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), self.detector_parameters())
        self.jpeg = None
        self.export_frame = None
        self.frame_number = 0
        self.frame_time = 0
        self.last_good = 0
        self.state = {'status': 'STARTING', 'valid': False}
        self.goal = None
        self.context = None
        self.camera_model = None
        self.raw = None
        self.history = deque(maxlen=12)
        self.marker_region = MarkerRegion(args.require_tag_selection)
        self.pair_tracker = PairImageReference(args.image_min_edge_px, args.pixel_tolerance)
        self.calibration_mode = False
        self.calibrator = self.new_calibrator()
        self.fps = 0
        self.capture_settings = {}
        self.message = ''

    @staticmethod
    def detector_parameters():
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        p.minMarkerPerimeterRate = 0.015
        p.adaptiveThreshWinSizeMin = 3
        p.adaptiveThreshWinSizeMax = 31
        p.adaptiveThreshWinSizeStep = 4
        p.perspectiveRemovePixelPerCell = 8
        return p

    def detect_dual_markers(self, frame):
        """Detect AprilTags in dual-image mode, falling back to 2x upsampling on low-res frames."""
        # Padding permits tags with little white margin at the sensor boundary.
        pad = 24
        padded = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        corners, ids, _ = self.detector.detectMarkers(padded)
        corners = [np.asarray(c, dtype=np.float32) - pad for c in corners]
        found = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
        matching = sum(1 for value in found if value == self.args.tag_id)
        if matching < 2 and max(frame.shape[:2]) <= 960 and isinstance(self.detector, cv2.aruco.ArucoDetector):
            up = cv2.resize(padded, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            up_corners, up_ids, _ = self.detector.detectMarkers(up)
            if up_ids is not None:
                existing_centers = [
                    np.asarray(corners[i], dtype=np.float32).reshape(4, 2).mean(axis=0)
                    for i, value in enumerate(found) if value == self.args.tag_id
                ]
                merged_corners = list(corners)
                merged_ids = list(found)
                for up_c, up_v in zip(up_corners, np.asarray(up_ids).reshape(-1).tolist()):
                    pts_orig = (np.asarray(up_c, dtype=np.float32) - 0.5) / 2.0 - pad
                    if up_v == self.args.tag_id:
                        center = pts_orig.reshape(4, 2).mean(axis=0)
                        if any(float(np.linalg.norm(center - prev_c)) < 8.0 for prev_c in existing_centers):
                            continue
                        existing_centers.append(center)
                    merged_corners.append(pts_orig)
                    merged_ids.append(up_v)
                corners = merged_corners
                ids = np.asarray(merged_ids, dtype=np.int32).reshape(-1, 1)
        return corners, ids

    def new_calibrator(self):
        a = self.args
        return Calibrator(a.squares_x, a.squares_y, a.square_mm, a.marker_mm, a.board_dictionary, a.legacy_board)

    def switching(self):
        return self.requested_source != self.source or self.requested_resolution != self.resolution

    def intrinsics_path(self, image_size=None, *, for_write=False):
        if self.source in self.custom_calibration:
            return self.custom_calibration[self.source]
        key = camera_key(self.source)
        size = list(image_size or (self.context['image_size'] if self.context else self.requested_resolution))
        if size == [1280, 720]:
            return self.data / 'calibration' / f'{key}.json'
        return self.data / 'calibration' / f'{key}_{size[0]}x{size[1]}.json'

    def goal_path(self, image_size=None):
        size = list(image_size or (self.context['image_size'] if self.context else self.requested_resolution))
        key = camera_key(self.source)
        if size == [1280, 720]:
            return self.data / 'goals' / f'{key}.json'
        return self.data / 'goals' / f'{key}_{size[0]}x{size[1]}.json'

    def available_goal_resolutions(self):
        goals_dir = self.data / 'goals'
        key = camera_key(self.source)
        if not goals_dir.is_dir():
            return []
        resolutions = []
        seen = set()
        for candidate in [goals_dir / f'{key}.json', *sorted(goals_dir.glob(f'{key}_*.json'))]:
            if not candidate.is_file():
                continue
            try:
                saved = json.loads(candidate.read_text(encoding='utf-8'))
                ctx = saved.get('context', {})
                if saved.get('schema_version') != 1 or ctx.get('camera') != self.source:
                    continue
                size = ctx.get('image_size')
                if not isinstance(size, list) or len(size) != 2:
                    continue
                wh = tuple(validate_resolution(size[0], size[1]))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if wh not in seen:
                seen.add(wh)
                resolutions.append(list(wh))
        return sorted(resolutions)

    def saved_goal_summary(self):
        # Metadata only: validate against live optics later in prepare_model.
        # The paused page should not say "no reference" when one is on disk.
        try:
            saved = json.loads(self.goal_path().read_text(encoding='utf-8'))
            ctx = saved.get('context', {})
            if saved.get('schema_version') != 1 or ctx.get('camera') != self.source:
                return None
            summary = {key: saved.get(key) for key in ('kind', 'created_at', 'orientation_only')}
            summary['image_size'] = ctx.get('image_size')
            return summary
        except (OSError, ValueError, AttributeError):
            return None

    def reset(self):
        self.pair_tracker.reset()
        self.marker_region.clear()
        self.restoration.invalidate('CAMERA_CHANGED')
        self.restoration.context = None
        self.restoration.baseline = None
        self.restoration.baseline_image = None
        self.history.clear()
        self.context = None
        self.camera_model = None
        self.goal = None
        self.state = {'status': 'STARTING', 'valid': False}
        self.raw = None
        self.calibrator = self.new_calibrator()
        self.last_good = 0
        self.jpeg = None
        self.export_frame = None

    def prepare_model(self, frame):
        h, w = frame.shape[:2]
        if self.args.dual_image_reference:
            self.camera_model = None, None, False
            self.context = dict(camera=self.source, image_size=[w, h], family='36h11', tag_id=self.args.tag_id,
                                tag_size_mm=self.args.tag_size_mm, coordinate_space='raw_image_pixels')
            self.goal = None
            self.message = ''
            if self.goal_path().exists():
                try:
                    self.load_goal()
                except (ValueError, KeyError, OSError) as e:
                    self.message = str(e)
            return
        path = self.intrinsics_path()
        if path.exists():
            metadata = json.loads(path.read_text())
            if metadata.get('camera') and canonical_source(metadata['camera']) != self.source:
                raise ValueError('该内参文件属于另一台相机，请选择当前相机的内参')
        k, d, calibrated, fingerprint = intrinsics(self.intrinsics_path(), w, h, self.args.hfov_deg)
        if self.args.goal_rpy_deg is not None and not calibrated:
            raise ValueError('指定数值目标角度需要实测内参；请先标定或加载内参')
        self.camera_model = k, d, calibrated
        self.context = dict(camera=self.source, image_size=[w, h], family='36h11', tag_id=self.args.tag_id,
                            tag_size_mm=self.args.tag_size_mm, intrinsics_fingerprint=fingerprint, calibrated=calibrated)
        if self.goal_path().exists():
            try:
                self.load_goal()
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as e:
                self.message = str(e)
        if self.args.goal_rpy_deg is not None and calibrated:
            goal = np.eye(4)
            goal[:3, :3] = from_rpy(self.args.goal_rpy_deg)
            if self.args.goal_position_mm is not None:
                goal[:3, 3] = np.asarray(self.args.goal_position_mm) / 1000
            self.goal = dict(schema_version=1, context=self.context.copy(), kind='pose', T_tag_camera=goal.tolist(),
                             orientation_only=self.args.goal_position_mm is None, created_at=utc_now())

    def load_goal(self):
        data = json.loads(self.goal_path().read_text())
        if self.args.dual_image_reference:
            if data.get('kind') != 'image_pair':
                raise ValueError('旧文件只记录了单码参考，已保留；请在满意位置记录一次双码参考')
            if data.get('schema_version') != 1 or data.get('context') != self.context:
                raise ValueError('双码参考与当前相机或原图配置不一致，请重新记录')
            validate_pair(data.get('corners'), self.context['image_size'])
            if data.get('geometry') not in ('corners', 'bounds'):
                raise ValueError('双码参考的几何类型无效')
            self.goal = data
            self.message = ''
            return
        if data.get('schema_version') != 1 or data.get('context') != self.context:
            raise ValueError('已有目标与当前相机、分辨率、内参或码尺寸不一致，请重新记录目标')
        if data.get('kind') not in ('pose', 'image'):
            raise ValueError('目标文件类型无效')
        if (data['kind'] == 'pose') != self.context['calibrated']:
            raise ValueError('目标类型与当前内参模式不一致')
        if data['kind'] == 'pose':
            t = np.asarray(data['T_tag_camera'], float)
            if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(t[:3, :3]), 1):
                raise ValueError('目标变换矩阵无效')
        elif np.asarray(data.get('corners')).shape != (4, 2) or not np.isfinite(data['corners']).all():
            raise ValueError('目标角点无效')
        self.goal = data

    def invalidate(self, status, **extra):
        self.export_frame = None
        self.history.clear()
        self.pair_tracker.reset()
        self.state = dict(status=status, valid=False, stable=False, matched=False, **extra)

    def process(self, frame, now):
        self.raw = frame.copy()
        if self.camera_model is None:
            self.prepare_model(frame)
        elif self.context['image_size'] != [frame.shape[1], frame.shape[0]]:
            self.pair_tracker.reset()
            self.marker_region.clear()
            self.history.clear()
            self.camera_model = None
            self.context = None
            self.goal = None
            self.prepare_model(frame)
        k, d, calibrated = self.camera_model
        if self.calibration_mode:
            self.restoration.invalidate('CALIBRATING')
            count = self.calibrator.detect(frame)
            self.invalidate('CALIBRATING', charuco_corners=count)
            return frame
        if self.args.dual_image_reference:
            corners, ids = self.detect_dual_markers(frame)
            reference = self.goal['corners'] if self.goal else None
            geometry = self.goal.get('geometry', 'corners') if self.goal else 'corners'
            self.state = self.pair_tracker.process(frame, corners, ids, self.args.tag_id, now, reference, geometry)
            return frame
        corners, ids, _ = self.detector.detectMarkers(frame)
        if self.args.environment_overlay:
            self.restoration.update(corners, ids, frame.shape, k, d, self.context, now)
            self.restoration.overlay_frame(frame)
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        pts, selection_status, found = self.marker_region.choose(corners, ids, self.args.tag_id, frame.shape[1], frame.shape[0], now)
        if self.marker_region.roi:
            x0, y0, x1, y1 = np.rint(np.asarray(self.marker_region.roi) * [frame.shape[1], frame.shape[0], frame.shape[1], frame.shape[0]]).astype(int)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (235, 125, 220), 1)
        if pts is None:
            self.invalidate(selection_status, detected_ids=found)
            return frame
        if (pts[:, 0] < 4).any() or (pts[:, 0] > frame.shape[1] - 5).any() or (pts[:, 1] < 4).any() or (pts[:, 1] > frame.shape[0] - 5).any():
            self.invalidate('TAG_AT_EDGE', detected_ids=found)
            return frame
        if not calibrated:
            return self.process_image_reference(frame, now, pts, found)
        t_camera_tag, quality, status = estimate(pts, self.args.tag_size_mm / 1000, k, d, self.args.min_edge_px, self.args.max_reprojection_px)
        if t_camera_tag is None:
            self.invalidate(status, quality=quality, detected_ids=found)
            return frame
        if now - self.last_good > .4:
            self.history.clear()
        self.last_good = now
        t_tag_camera = inverse(t_camera_tag)
        self.history.append((now, t_tag_camera, pts))
        smooth = mean_transform([item[1] for item in list(self.history)[-5:]])
        position_jitter = max(np.linalg.norm(item[1][:3, 3] - smooth[:3, 3]) * 1000 for item in self.history)
        angle_jitter = max(rotation_degrees(item[1][:3, :3] @ smooth[:3, :3].T) for item in self.history)
        mean_corners = np.mean([item[2] for item in self.history], axis=0)
        pixel_jitter = max(float(np.sqrt(np.mean(np.sum((item[2] - mean_corners) ** 2, axis=1)))) for item in self.history)
        stable = len(self.history) == self.history.maxlen and now - self.history[0][0] >= .35 and pixel_jitter <= 1.2
        if calibrated:
            stable = stable and position_jitter <= 2 and angle_jitter <= 2
        rv = cv2.Rodrigues(t_camera_tag[:3, :3])[0]
        cv2.drawFrameAxes(frame, k, d, rv, t_camera_tag[:3, 3], self.args.tag_size_mm / 1000 * .7, 2)
        state = dict(status='TRACKING' if calibrated else 'PREVIEW', valid=True, stable=bool(stable), matched=False,
                     detected_ids=found, quality=quality, corners=pts.tolist(),
                     camera_position_mm=(smooth[:3, 3] * 1000).tolist(), camera_rpy_deg=rpy_degrees(smooth[:3, :3]),
                     T_tag_camera=smooth.tolist(), T_camera_tag=inverse(smooth).tolist(),
                     jitter=dict(position_mm=float(position_jitter), rotation_deg=float(angle_jitter), corners_px=pixel_jitter))
        if self.goal:
            if self.goal['kind'] == 'pose':
                target = np.array(self.goal['T_tag_camera'])
                error = pose_error(smooth, target)
                raw_error = pose_error(t_tag_camera, target)
                rotation_ok = max(error['rotation_deg'], raw_error['rotation_deg']) <= self.args.rotation_tolerance_deg
                position_ok = max(error['distance_mm'], raw_error['distance_mm']) <= self.args.position_tolerance_mm
                state.update(error=error, orientation_only=self.goal.get('orientation_only', False))
                state['matched'] = bool(stable and rotation_ok and (position_ok or state['orientation_only']))
                if not state['orientation_only']:
                    goal_camera_tag = inverse(target)
                    goal_pts = cv2.projectPoints(object_points(self.args.tag_size_mm / 1000), cv2.Rodrigues(goal_camera_tag[:3, :3])[0], goal_camera_tag[:3, 3], k, d)[0]
                    if np.isfinite(goal_pts).all() and np.max(np.abs(goal_pts)) < 1e6:
                        cv2.polylines(frame, [goal_pts.astype(np.int32)], True, (255, 220, 0), 2)
            else:
                goal_pts = np.array(self.goal['corners'])
                pixel_error = float(np.sqrt(np.mean(np.sum((pts - goal_pts) ** 2, axis=1))))
                state.update(image_error_px=pixel_error, image_matched=bool(stable and pixel_error <= self.args.pixel_tolerance))
                cv2.polylines(frame, [goal_pts.astype(np.int32)], True, (255, 220, 0), 2)
        self.add_comparison(frame, state, pts)
        self.state = state
        return frame

    def add_comparison(self, frame, state, pts):
        reference = self.goal.get('corners') if self.goal else None
        if reference is not None:
            state['comparison'] = compare_corners(pts, reference)
        draw_comparison(frame, pts, reference)

    def process_image_reference(self, frame, now, pts, found):
        """Use detected 2D corners without fitting a pose from assumed intrinsics."""
        edge = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).min())
        if edge < scaled_min_edge_px(self.args.image_min_edge_px, frame.shape[1], frame.shape[0]):
            self.invalidate('TAG_TOO_SMALL', detected_ids=found, quality={'min_edge_px': edge})
            return frame
        if now - self.last_good > .4:
            self.history.clear()
        self.last_good = now
        self.history.append((now, None, pts))
        mean_corners = np.mean([item[2] for item in self.history], axis=0)
        jitter = max(float(np.sqrt(np.mean(np.sum((item[2] - mean_corners) ** 2, axis=1)))) for item in self.history)
        stable = len(self.history) == self.history.maxlen and now - self.history[0][0] >= .35 and jitter <= 1.2
        state = dict(status='PREVIEW', valid=True, stable=bool(stable), matched=False,
                     detected_ids=found, corners=pts.tolist(), quality={'min_edge_px': edge},
                     jitter={'corners_px': jitter})
        if self.goal and self.goal['kind'] == 'image':
            goal_pts = np.array(self.goal['corners'])
            error = float(np.sqrt(np.mean(np.sum((pts - goal_pts) ** 2, axis=1))))
            state.update(image_error_px=error, image_matched=bool(stable and error <= self.args.pixel_tolerance))
        self.add_comparison(frame, state, pts)
        self.state = state
        return frame

    def publish_frame(self, output, captured_at=None):
        """Commit both images from one processed frame while holding self.lock."""
        self.export_frame = None
        ok, jpg = cv2.imencode('.jpg', output, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            self.jpeg = None
            return
        self.jpeg = jpg.tobytes()
        self.frame_number += 1
        self.frame_time = time.monotonic()
        if self.state['status'] not in ('CONFIG_ERROR', 'WORKER_FAILED') and self.raw is not None:
            metadata = dict(camera=self.source, frame_number=self.frame_number, captured_at=captured_at or utc_now(),
                            context=deepcopy(self.context), reference=deepcopy(self.goal),
                            detection=deepcopy(self.state))
            # process() owns a fresh raw copy; annotated must be copied before reuse.
            self.export_frame = (self.raw, output.copy(), metadata)

    def save_current_images(self):
        with self.lock:
            if (not self.capture_enabled.is_set() or self.switching()
                    or self.export_frame is None or not self.frame_time or time.monotonic() - self.frame_time > 1):
                raise ValueError('请先开启相机并等待实时画面；保存图片不会自动打开摄像头')
            # The committed pair is immutable; subsequent frames cannot change these arrays.
            raw, annotated, metadata = self.export_frame
        return save_images(self.data, raw, annotated, metadata)

    def run(self):
        capture = None
        failed = 0
        previous_frame = None
        try:
            while not self.stop.is_set():
                if not self.capture_enabled.is_set():
                    if capture is not None:
                        capture.release()
                        capture = None
                    with self.lock:
                        self.capture_open = False
                        self.invalidate('CAMERA_PAUSED')
                        self.restoration.invalidate('CAMERA_PAUSED')
                        self.raw = None
                        self.jpeg = None
                        self.frame_time = 0
                    previous_frame = None
                    self.stop.wait(.1)
                    continue
                if self.switching() or capture is None:
                    if capture is not None:
                        capture.release()
                    with self.lock:
                        source_changed = self.requested_source != self.source
                        res_changed = self.requested_resolution != self.resolution
                        if source_changed or res_changed:
                            self.source = self.requested_source
                            self.resolution = list(self.requested_resolution)
                            self.args.width, self.args.height = self.resolution
                            self.reset()
                        self.invalidate('OPENING_CAMERA')
                        target_source = self.source
                        target_w, target_h = self.resolution
                    capture = cv2.VideoCapture(target_source, cv2.CAP_V4L2)
                    self.capture_open = capture.isOpened()
                    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
                    capture.set(cv2.CAP_PROP_FPS, self.args.fps)
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.capture_settings = {name: capture.get(prop) for name, prop in (
                        ('width', cv2.CAP_PROP_FRAME_WIDTH), ('height', cv2.CAP_PROP_FRAME_HEIGHT),
                        ('fps', cv2.CAP_PROP_FPS), ('fourcc', cv2.CAP_PROP_FOURCC))}
                    if not capture.isOpened():
                        with self.lock:
                            self.invalidate('CAMERA_UNAVAILABLE')
                            self.jpeg = None
                        capture.release()
                        capture = None
                        self.capture_open = False
                        self.stop.wait(2)
                        continue
                started = time.monotonic()
                ok, frame = capture.read()
                if not ok:
                    failed += 1
                    with self.lock:
                        self.invalidate('CAMERA_READ_FAILED')
                        self.jpeg = None
                    if failed >= 3:
                        capture.release()
                        capture = None
                        self.capture_open = False
                    self.stop.wait(.2)
                    continue
                failed = 0
                captured_at = utc_now()
                with self.lock:
                    if not self.capture_enabled.is_set() or self.switching():
                        continue
                    try:
                        output = self.process(frame, started)
                    except (ValueError, KeyError, cv2.error) as e:
                        self.invalidate('CONFIG_ERROR', detail=str(e))
                        output = frame
                    status = self.state['status']
                    if self.state.get('matched'):
                        status = 'MATCH ANGLE' if self.state.get('orientation_only') else 'MATCH TARGET'
                    elif self.state.get('image_matched'):
                        status = 'IMAGE MATCH - NOT METRIC CALIBRATION'
                    color = (100, 240, 100) if self.state.get('matched') else (40, 200, 255)
                    if not self.args.dual_image_reference:
                        cv2.rectangle(output, (0, 0), (output.shape[1], 47), (25, 30, 37), -1)
                        cv2.putText(output, status, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, .72, color, 2, cv2.LINE_AA)
                    self.publish_frame(output, captured_at)
                    if previous_frame is not None:
                        self.fps = .9 * self.fps + .1 / max(started - previous_frame, .001)
                    previous_frame = started
                self.stop.wait(max(0, 1 / self.args.fps - (time.monotonic() - started)))
        except Exception:
            logging.exception('Camera worker failed')
            with self.lock:
                self.invalidate('WORKER_FAILED')
        finally:
            if capture is not None:
                capture.release()
            self.capture_open = False

    def snapshot(self):
        with self.lock:
            out = self.state.copy()
            age = time.monotonic() - self.frame_time if self.frame_time else None
            if age is None or age > 1.0:
                out.update(status='STALE' if age is not None else out['status'], valid=False, stable=False, can_record=False, matched=False, image_matched=False)
                for key in ('T_tag_camera', 'T_camera_tag', 'camera_position_mm', 'camera_rpy_deg', 'error', 'comparison', 'corners', 'image_error_px', 'current_markers', 'pair_comparison', 'pair_rms_px', 'worst_corner_px', 'image_angle'):
                    out.pop(key, None)
            out.update(camera=self.source, cameras=list_cameras(), context=self.context,
                       requested_resolution=list(self.requested_resolution),
                       active_resolution=list(self.context['image_size']) if self.context else None,
                       resolution_presets=RESOLUTION_PRESETS,
                       available_goal_resolutions=self.available_goal_resolutions(),
                       mode='dual_image_reference' if self.args.dual_image_reference else 'single_tag',
                       selection=self.marker_region.snapshot(), tag_config=dict(id=self.args.tag_id, size_mm=self.args.tag_size_mm),
                       camera_enabled=self.capture_enabled.is_set(), camera_open=self.capture_open,
                       frame_age_s=age, frame_number=self.frame_number, fps=round(self.fps, 1),
                       calibrated=bool(self.camera_model and self.camera_model[2]), goal=self.goal, saved_goal=self.saved_goal_summary(),
                       calibration_mode=self.calibration_mode, calibration_samples=len(self.calibrator.samples),
                       board=self.calibrator.spec, message=self.message,
                       tolerances=dict(position_mm=self.args.position_tolerance_mm, rotation_deg=self.args.rotation_tolerance_deg, image_px=self.args.pixel_tolerance))
            environment_fresh = age is not None and age <= 1 and not self.switching() and self.state['status'] not in ('CAMERA_PAUSED', 'CAMERA_READ_FAILED', 'CAMERA_UNAVAILABLE', 'OPENING_CAMERA', 'CONFIG_ERROR', 'CALIBRATING', 'WORKER_FAILED', 'STARTING')
            out['restoration'] = self.restoration.snapshot(fresh=environment_fresh)
            return out

    def require_fresh(self, stable=False, *, for_pair_capture=False):
        state = self.snapshot()
        if for_pair_capture:
            ready = state.get('can_record') or (state['valid'] and (not stable or state.get('stable')))
        else:
            ready = state['valid'] and (not stable or state.get('stable'))
        if self.switching() or not ready:
            raise ValueError('请等待两张码同时稳定，或使用手动框定参考' if self.args.dual_image_reference else '请保持单个标记清晰可见，并静止约 1 秒；当前数据无效或尚未稳定')

    def save_pair_reference(self, corners, geometry, source):
        points = validate_pair(corners, self.context['image_size'])
        # A/B are positional labels; both printed tag IDs are 0.
        points = points[sorted(range(2), key=lambda i: tuple(points[i].mean(axis=0)))]
        goal = dict(schema_version=1, kind='image_pair', context=self.context.copy(), created_at=utc_now(),
                    corners=points.tolist(), geometry=geometry, source=source, labels=['A', 'B'])
        backup = save_with_history(self.goal_path(), goal)
        self.goal = goal
        self.message = ''
        self.invalidate('PAIR_TRACKING')
        return dict(message='两个参考框已固定在原图坐标；调相机时不要再次更新参考'+('；旧文件已按 UTC+8 备份' if backup else ''),
                    backup=backup, reference_created_at=goal['created_at'])

    def action(self, action, payload):
        if action == 'save_images':
            return self.save_current_images()
        with self.lock:
            if action == 'camera_start':
                if self.capture_enabled.is_set():
                    return '相机已开启'
                self.marker_region.clear()
                self.capture_enabled.set()
                self.invalidate('OPENING_CAMERA')
                return '正在开启相机；用完请点击释放相机'
            if action == 'camera_stop':
                self.marker_region.clear()
                self.capture_enabled.clear()
                self.invalidate('CAMERA_PAUSED')
                self.restoration.invalidate('CAMERA_PAUSED')
                self.raw = None
                self.jpeg = None
                self.frame_time = 0
                return '正在释放相机，网页可以继续保留'
            if action == 'resolution':
                w, h = validate_resolution(payload.get('width'), payload.get('height'))
                self.marker_region.clear()
                if not self.capture_enabled.is_set():
                    self.requested_resolution = [w, h]
                    self.resolution = [w, h]
                    self.args.width, self.args.height = w, h
                    self.reset()
                    self.invalidate('CAMERA_PAUSED')
                    self.restoration.invalidate('CAMERA_PAUSED')
                    self.message = ''
                    return dict(
                        message=f'采集分辨率已设为 {w} × {h}；开启相机后生效',
                        requested_resolution=[w, h],
                    )
                if [w, h] == self.requested_resolution == self.resolution and self.capture_open:
                    return dict(message=f'当前采集分辨率已是 {w} × {h}', requested_resolution=[w, h])
                self.requested_resolution = [w, h]
                self.args.width, self.args.height = w, h
                self.invalidate('SWITCHING_RESOLUTION')
                self.raw = None
                self.jpeg = None
                self.export_frame = None
                self.frame_time = 0
                return dict(
                    message=f'正在切换相机分辨率至 {w} × {h}…',
                    requested_resolution=[w, h],
                )
            if self.switching() and action not in ('camera', 'resolution', 'camera_stop', 'quit'):
                raise ValueError('相机参数正在切换，请等待新的实时画面')
            if self.args.dual_image_reference and action in ('goal', 'orientation_goal', 'pair_goal', 'pair_manual_goal'):
                if not self.capture_enabled.is_set() or self.raw is None or not self.frame_time or time.monotonic()-self.frame_time > 1:
                    raise ValueError('请先开启相机并等待实时画面')
                if action == 'pair_manual_goal':
                    if payload.get('image_size') != self.context['image_size']:
                        raise ValueError('画面尺寸已变化，请重新框定')
                    return self.save_pair_reference(payload.get('corners'), 'bounds', 'manual_visible_boxes')
                self.require_fresh(stable=True, for_pair_capture=True)
                return self.save_pair_reference(self.pair_tracker.reference_for_capture(), self.goal.get('geometry', 'corners') if self.goal else 'corners',
                                                'detected_with_short_tracking' if self.state.get('estimated') else 'detected')
            if self.args.dual_image_reference and action in ('save', 'selection_roi', 'clear_selection', 'calibration_mode', 'capture', 'calibrate'):
                raise ValueError('当前为双码固定画面套框模式')
            if action in ('selection_roi', 'clear_selection'):
                if not self.capture_enabled.is_set() or self.raw is None or not self.frame_time or time.monotonic() - self.frame_time > 1:
                    raise ValueError('请先开启相机并等待实时画面，再框选要使用的码')
                if action == 'selection_roi':
                    self.marker_region.set(payload.get('roi'))
                else:
                    self.marker_region.clear()
                self.invalidate('SELECTING_TAG')
                return '选区已更新；请只框住原来那张码，并静止约 1 秒' if action == 'selection_roi' else '已恢复全画面检测；多个相同 ID 需要框选'
            if action == 'camera':
                source = canonical_source(str(payload.get('source', '')))
                if source not in [c['source'] for c in list_cameras()]:
                    raise ValueError('请选择已检测到的相机')
                self.requested_source = source
                self.invalidate('SWITCHING_CAMERA')
                self.jpeg = None
                return '正在切换相机'
            if action == 'environment_save':
                if not self.snapshot()['restoration'].get('can_capture') or self.raw is None:
                    raise ValueError('当前环境标记尚未完整、稳定或实时画面已过期，无法建立搬迁基准')
                metadata = json.loads(self.intrinsics_path().read_text()) if self.intrinsics_path().exists() else None
                settings = dict(capture=self.capture_settings)
                try:
                    result = subprocess.run(['v4l2-ctl', '-d', self.source, '--list-ctrls'], capture_output=True, text=True, timeout=.5)
                    settings['uvc_controls_text'] = result.stdout if result.returncode == 0 else '无法读取UVC控制值'
                except (OSError, subprocess.TimeoutExpired):
                    settings['uvc_controls_text'] = '未能读取；请在备注中记录对焦/曝光/白平衡设置'
                identifier = self.restoration.save(self.raw, payload.get('label', ''), payload.get('notes', ''),
                                                   payload.get('mounts_checked') is True,
                                                   self.camera_model[0], self.camera_model[1], metadata, settings)
                return {'message': '搬迁前基准已保存；请下载到另一台电脑备份', 'baseline_id': identifier,
                        'download': '/environment/bundle/' + identifier + '.zip'}
            if action == 'environment_load':
                self.restoration.load(payload.get('id', ''))
                return '已载入搬迁前基准；按桌面/相机、底座、桌布的顺序恢复'
            if action == 'environment_overlay':
                self.restoration.overlay = bool(payload.get('enabled'))
                return '参考照片叠加已开启' if self.restoration.overlay else '参考照片叠加已关闭'
            if action == 'load':
                self.load_goal()
                return '已载入目标'
            if action in ('goal', 'orientation_goal'):
                self.require_fresh(stable=True)
                if self.switching():
                    raise ValueError('正在切换相机参数')
                new_goal = dict(schema_version=1, context=self.context.copy(), created_at=utc_now(), kind='pose' if self.camera_model[2] else 'image')
                new_goal['corners'] = np.mean([x[2] for x in self.history], axis=0).tolist()
                if self.marker_region.roi:
                    new_goal['selection_roi_at_capture'] = self.marker_region.roi.copy()
                if self.camera_model[2]:
                    new_goal['T_tag_camera'] = mean_transform([x[1] for x in self.history]).tolist()
                    new_goal['orientation_only'] = action == 'orientation_goal'
                backup = save_with_history(self.goal_path(), new_goal)
                self.goal = new_goal
                kind = '参考朝向' if action == 'orientation_goal' and self.camera_model[2] else '目标姿态' if self.camera_model[2] else '画面参考'
                message = ('已更新默认' if backup else '已保存默认') + kind
                if backup:
                    stamp = datetime.fromisoformat(backup['archived_at']).strftime('%Y-%m-%d %H:%M:%S')
                    message += '；旧参考已备份（UTC+8 ' + stamp + '）'
                return dict(message=message, backup=backup, reference_created_at=new_goal['created_at'])
            if action == 'save':
                self.require_fresh(stable=True)
                if not self.camera_model[2]:
                    raise ValueError('尚无实测内参，不能导出精确外参；请先完成内参标定')
                export = dict(schema_version=1, created_at=utc_now(), context=self.context.copy(),
                              units='metres', convention='T_a_b maps coordinates in b into a',
                              tag_axes='x right, y up, z out of printed front face; origin at black-square center',
                              camera_axes='OpenCV optical: x right, y down, z forward',
                              T_tag_camera=self.state['T_tag_camera'], T_camera_tag=self.state['T_camera_tag'],
                              quality=self.state.get('quality'), goal=self.goal, error=self.state.get('error'),
                              robot_base_calibrated=False)
                name = datetime.now().strftime('extrinsics_%Y%m%d_%H%M%S_%f.json')
                atomic_json(self.data / 'exports' / name, export)
                return {'message': '已保存外参（相对 Tag）', 'download': '/exports/' + name}
            if action == 'calibration_mode':
                self.calibration_mode = bool(payload.get('enabled'))
                self.invalidate('CALIBRATING' if self.calibration_mode else 'STARTING')
                self.calibrator.latest = None
                return '内参采集模式已开启' if self.calibration_mode else '已返回 AprilTag 对齐'
            if action == 'capture':
                if not self.calibration_mode or self.raw is None or time.monotonic() - self.frame_time > 1:
                    raise ValueError('请开启内参标定模式并等待实时画面')
                count = self.calibrator.capture(self.raw, self.data / 'samples' / camera_key(self.source))
                return f'已采集 {count} 个视角'
            if action == 'clear_samples':
                self.calibrator = self.new_calibrator()
                return '已清空本次内参样本（已存档的图片保留）'
            if action == 'calibrate':
                result = self.calibrator.solve(self.source)
                path = self.intrinsics_path(for_write=True)
                atomic_json(path, result)
                if self.args.calibration:
                    self.custom_calibration[self.source] = path
                self.goal = None
                self.history.clear()
                self.camera_model = None
                self.calibration_mode = False
                self.invalidate('STARTING')
                return f"内参已保存，RMS={result['rms_px']:.3f}px。请重新记录目标姿态。"
            if action == 'quit':
                self.stop.set()
                return '服务正在退出，相机即将释放'
            raise ValueError('未知操作')


def create_app(tracker):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16384
    token = secrets.token_urlsafe(24)

    @app.get('/')
    def index():
        page = 'pair_image.html' if tracker.args.dual_image_reference else 'single_tag.html'
        return (ROOT / 'web' / page).read_text(encoding='utf-8').replace('__CSRF_TOKEN__', token), 200, {'Cache-Control': 'no-store'}

    @app.get('/api/state')
    def state():
        return jsonify(tracker.snapshot())

    @app.get('/frame.jpg')
    def frame():
        with tracker.lock:
            jpeg = tracker.jpeg
        if jpeg is None:
            return Response(status=503)
        return Response(jpeg, mimetype='image/jpeg', headers={'Cache-Control': 'no-store'})

    @app.get('/api/environment/baselines')
    def environment_baselines():
        with tracker.lock:
            return jsonify(tracker.restoration.list_baselines())

    @app.get('/snapshots/<identifier>/<name>')
    def download_snapshot(identifier, name):
        path = snapshot_file(tracker.data, identifier, name)
        if path is None:
            return Response(status=404)
        return send_file(path, as_attachment=True, download_name=identifier + '_' + name, max_age=0)

    @app.get('/environment/reference.jpg')
    def environment_reference():
        with tracker.lock:
            baseline = tracker.restoration.baseline
            if baseline is None:
                return Response(status=404)
            path = tracker.restoration.data / 'baselines' / baseline['id'] / 'reference.jpg'
        return send_file(path, mimetype='image/jpeg', max_age=0)

    @app.get('/environment/bundle/<identifier>.zip')
    def environment_bundle(identifier):
        try:
            with tracker.lock:
                path = tracker.restoration.export(identifier)
            return send_file(path, as_attachment=True)
        except (ValueError, OSError):
            return Response(status=404)

    @app.post('/api/action/<action>')
    def action(action):
        if request.headers.get('X-Action-Token') != token:
            return jsonify(error='请刷新本机界面后重试'), 403
        origin = request.headers.get('Origin')
        if origin and urlparse(origin).netloc != request.host:
            return jsonify(error='不接受跨站操作'), 403
        try:
            result = tracker.action(action, request.get_json(silent=True) or {})
            return jsonify(result if isinstance(result, dict) else {'message': result})
        except (ValueError, KeyError, OSError, cv2.error) as e:
            return jsonify(error=str(e)), 409

    @app.get('/exports/<name>')
    def download(name):
        if Path(name).name != name or not name.startswith('extrinsics_') or not name.endswith('.json'):
            return Response(status=404)
        path = tracker.data / 'exports' / name
        if not path.is_file():
            return Response(status=404)
        return send_file(path, as_attachment=True)

    return app


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--camera', default='0')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, default=20)
    p.add_argument('--tag-size-mm', type=float, default=30)
    p.add_argument('--tag-id', type=int, default=0)
    p.add_argument('--dual-image-reference', action='store_true', help='Align two fixed outlines in absolute raw image coordinates')
    p.add_argument('--require-tag-selection', action='store_true', help='Require explicit region selection each session when identical tags are present')
    p.add_argument('--calibration')
    p.add_argument('--data-dir', default=str(ROOT / 'data'))
    p.add_argument('--environment-layout', default=str(ROOT / 'environment_layout.json'))
    p.add_argument('--environment-overlay', action='store_true', help='Enable legacy multi-marker reference overlay')
    p.add_argument('--start-paused', action='store_true', help='Serve the page without opening a camera until requested')
    p.add_argument('--host', default=os.environ.get('APRILTAG_HOST', 'localhost'))
    p.add_argument('--port', type=int, default=int(os.environ.get('APRILTAG_PORT') or '0'))
    p.add_argument('--hfov-deg', type=float, default=70)
    p.add_argument('--position-tolerance-mm', type=float, default=5)
    p.add_argument('--rotation-tolerance-deg', type=float, default=2)
    p.add_argument('--pixel-tolerance', type=float, default=3)
    p.add_argument('--min-edge-px', type=float, default=28)
    p.add_argument('--image-min-edge-px', type=float, default=IMAGE_MIN_EDGE_PX)
    p.add_argument('--max-reprojection-px', type=float, default=2)
    p.add_argument('--goal-rpy-deg', type=float, nargs=3)
    p.add_argument('--goal-position-mm', type=float, nargs=3)
    p.add_argument('--squares-x', type=int, default=5)
    p.add_argument('--squares-y', type=int, default=7)
    p.add_argument('--square-mm', type=float, default=30)
    p.add_argument('--marker-mm', type=float, default=22)
    p.add_argument('--board-dictionary', default='DICT_4X4_50')
    p.add_argument('--legacy-board', action='store_true')
    a = p.parse_args(argv)
    try:
        validate_resolution(a.width, a.height)
    except ValueError as e:
        p.error(str(e))
    if a.tag_size_mm <= 0 or not 0 <= a.tag_id < 587 or not 10 < a.hfov_deg < 170 or min(a.width, a.height, a.fps, a.position_tolerance_mm, a.rotation_tolerance_deg, a.pixel_tolerance, a.min_edge_px, a.image_min_edge_px, a.max_reprojection_px) <= 0:
        p.error('尺寸、帧率、阈值必须为正，Tag ID 为 0–586，水平 FOV 在 10–170 度之间')
    if a.calibration and not Path(a.calibration).is_file():
        p.error('指定的内参文件不存在')
    if a.goal_position_mm and not a.goal_rpy_deg:
        p.error('--goal-position-mm 必须与 --goal-rpy-deg 一起使用')
    return a


def main():
    args = parse_args()
    cv2.setNumThreads(2)
    tracker = Tracker(args)
    server = create_server(create_app(tracker), host=args.host, port=args.port, threads=8)
    worker = threading.Thread(target=tracker.run, name='camera', daemon=True)
    http = threading.Thread(target=server.run, name='http', daemon=True)
    worker.start()
    http.start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: tracker.stop.set())
    bound_port = getattr(server, 'effective_port', args.port)
    print(f'AprilTag alignment: http://{args.host}:{bound_port} | camera={tracker.source}', flush=True)
    try:
        while not tracker.stop.wait(.5):
            if not worker.is_alive() or not http.is_alive():
                tracker.stop.set()
    finally:
        worker.join(timeout=5)
        server.close()


if __name__ == '__main__':
    main()
