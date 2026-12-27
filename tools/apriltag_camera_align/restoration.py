"""Migration references: one immutable snapshot, independent rigid/cloth anchors.

No robot actuation. Image matching is never promoted to metric verification.
"""
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import secrets
import time
import zipfile
import cv2
import numpy as np
from pose import atomic_json, estimate, inverse, mean_transform, pose_error, rotation_degrees


def load_layout(path):
    layout = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    markers = layout['markers']
    ids = [m['id'] for m in markers]
    if layout.get('schema_version') != 1 or layout.get('family') != '36h11' or len(ids) != len(set(ids)):
        raise ValueError('环境标记配置版本、字典或ID重复错误')
    if any(type(i) is not int or not 0 <= i < 587 for i in ids):
        raise ValueError('环境标记ID必须是0到586的整数')
    if any(m['group'] not in ('table', 'robot', 'cloth') or not 0 < m['size_mm'] < 1000 for m in markers):
        raise ValueError('环境标记角色或尺寸无效')
    table = [m for m in markers if m['group'] == 'table' and m['required']]
    if len(table) < 3 or layout['root_id'] not in [m['id'] for m in table]:
        raise ValueError('至少需要3个必需的桌面基准，其中一个为root_id')
    for name in ('image_tolerance_px', 'position_tolerance_mm', 'rotation_tolerance_deg', 'table_integrity_mm', 'table_integrity_deg'):
        if not np.isfinite(layout[name]) or layout[name] <= 0:
            raise ValueError('环境恢复阈值无效')
    return layout


def layout_hash(layout):
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()[:20]


def compatible_context(context):
    # The legacy single-tag selector does not define the environment root.
    return {k: context[k] for k in ('camera', 'image_size', 'intrinsics_fingerprint', 'calibrated')}


def validate_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{8}', value):
        raise ValueError('参考记录ID无效')
    return value


class EnvironmentRestore:
    def __init__(self, data_dir, layout_path):
        self.layout = load_layout(layout_path)
        self.config_hash = layout_hash(self.layout)
        self.data = Path(data_dir) / 'environment'
        self.histories = {m['id']: deque(maxlen=20) for m in self.layout['markers']}
        self.baseline = None
        self.baseline_image = None
        self.overlay = False
        self.latest = {}
        self.context = None
        self.last_time = None
        self.load_error = ''
        self.pointer_attempted = None
        self.report = {'status': 'NO_FRAME', 'can_capture': False, 'all_geometry_matched': False}

    def invalidate(self, reason='NO_FRAME'):
        self.latest = {}
        for h in self.histories.values():
            h.clear()
        self.report = dict(status=reason, can_capture=False, all_geometry_matched=False, rows=[])

    def list_baselines(self):
        result = []
        for path in sorted((self.data / 'baselines').glob('*/manifest.json'), reverse=True):
            try:
                manifest = json.loads(path.read_text())
                result.append({k: manifest[k] for k in ('id', 'created_at', 'label', 'mode')})
            except (OSError, ValueError, KeyError):
                continue
        return result[:100]

    def _check_baseline(self, manifest):
        def check_transform(value):
            t = np.asarray(value, dtype=float)
            if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(t[:3, :3]), 1):
                raise ValueError('基准矩阵无效')

        if manifest.get('schema_version') != 1 or manifest.get('ready_for_restore') is not True:
            raise ValueError('该记录不是完整的搬迁前基准')
        if manifest.get('layout_hash') != self.config_hash:
            raise ValueError('标记角色、实测尺寸或阈值与原记录不同，请使用记录中的environment_layout.json')
        if manifest.get('context') != compatible_context(self.context):
            raise ValueError('相机、分辨率或内参与基准不匹配，请使用备份中的相机配置')
        if manifest.get('mode') not in ('metric', 'image') or (manifest['mode'] == 'metric') != self.context['calibrated']:
            raise ValueError('基准模式与内参状态不一致')
        if manifest['mode'] == 'metric':
            check_transform(manifest.get('T_root_camera'))
        for m in self.layout['markers']:
            item = manifest['markers'].get(str(m['id']))
            if item is None:
                if m['required']:
                    raise ValueError('基准缺少必需标记')
                continue
            points = np.asarray(item['corners'])
            if points.shape != (4, 2) or not np.isfinite(points).all():
                raise ValueError('基准角点格式错误')
            if manifest['mode'] == 'metric':
                check_transform(item['T_root_marker'])

    def load(self, identifier):
        identifier = validate_id(identifier)
        if self.context is None:
            raise ValueError('等待相机配置就绪后再载入')
        directory = self.data / 'baselines' / identifier
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest.get('id') != identifier:
            raise ValueError('基准ID与目录不一致')
        self._check_baseline(manifest)
        image = cv2.imread(str(directory / 'reference.jpg'))
        if image is None or [image.shape[1], image.shape[0]] != self.context['image_size']:
            raise ValueError('基准照片缺失或分辨率不匹配')
        self.baseline, self.baseline_image = manifest, image
        self.load_error = ''
        key = hashlib.sha256(self.context['camera'].encode()).hexdigest()[:12]
        atomic_json(self.data / ('active_' + key + '.json'), {'id': identifier})
        self.invalidate('REFERENCE_LOADED')

    def update(self, corners, ids, frame_shape, k, d, context, now):
        if self.context != context:
            self.invalidate('CONTEXT_CHANGED')
            self.context = context.copy()
            self.baseline = None
            self.baseline_image = None
            self.pointer_attempted = None
            self.load_error = ''
        if self.pointer_attempted is None:
            self.pointer_attempted = True
            key = hashlib.sha256(context['camera'].encode()).hexdigest()[:12]
            pointer = self.data / ('active_' + key + '.json')
            if pointer.exists():
                try:
                    self.load(json.loads(pointer.read_text())['id'])
                except (OSError, ValueError, KeyError) as e:
                    self.load_error = str(e)
        if self.last_time is not None and now - self.last_time > .4:
            self.invalidate('FRAME_GAP')
        self.last_time = now
        found = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
        counts = Counter(found)
        rows = {}
        height, width = frame_shape[:2]
        for spec in self.layout['markers']:
            marker_id = spec['id']
            row = dict(spec, visible=False, stable=False, pose_valid=False, status='MISSING')
            history = self.histories[marker_id]
            if counts[marker_id] != 1:
                row['status'] = 'DUPLICATE_ID' if counts[marker_id] > 1 else 'MISSING'
                history.clear()
            else:
                pts = np.asarray(corners[found.index(marker_id)], np.float64).reshape(4, 2)
                edge = float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).min())
                row.update(visible=True, corners=pts.tolist(), min_edge_px=edge)
                at_edge = (pts[:, 0] < 8).any() or (pts[:, 0] > width - 9).any() or (pts[:, 1] < 8).any() or (pts[:, 1] > height - 9).any()
                if edge < 28 or at_edge:
                    row['status'] = 'AT_EDGE' if at_edge else 'TOO_SMALL'
                    history.clear()
                else:
                    pose, quality, pose_status = (None, {}, 'IMAGE_ONLY')
                    if context['calibrated']:
                        pose, quality, pose_status = estimate(pts, spec['size_mm'] / 1000, k, d)
                    history.append((now, pts, pose))
                    mean_pts = np.mean([x[1] for x in history], axis=0)
                    jitter = max(float(np.sqrt(np.mean(np.sum((x[1] - mean_pts) ** 2, axis=1)))) for x in history)
                    stable = len(history) == history.maxlen and now - history[0][0] >= .6 and jitter <= 1.2
                    row.update(status='READY' if stable else 'HOLD_STILL', stable=bool(stable), quality=quality,
                               corner_jitter_px=jitter, mean_corners=mean_pts.tolist(), pose_status=pose_status)
                    if pose is not None:
                        poses = [x[2] for x in history if x[2] is not None]
                        mean_pose = mean_transform(poses)
                        trans_jitter = max(np.linalg.norm(x[:3, 3] - mean_pose[:3, 3]) * 1000 for x in poses)
                        rot_jitter = max(rotation_degrees(x[:3, :3] @ mean_pose[:3, :3].T) for x in poses)
                        row.update(T_camera_marker=pose.tolist(), mean_T_camera_marker=mean_pose.tolist(), pose_valid=True,
                                   pose_stable=bool(stable and len(poses) == history.maxlen and trans_jitter <= 2 and rot_jitter <= 2))
            rows[marker_id] = row
        root = rows[self.layout['root_id']]
        if root.get('pose_valid'):
            root_from_camera = inverse(np.array(root['T_camera_marker']))
            for row in rows.values():
                if row.get('pose_valid'):
                    row['T_root_marker'] = (root_from_camera @ np.array(row['T_camera_marker'])).tolist()
            camera_pose = root_from_camera.tolist()
        else:
            camera_pose = None
        self.latest = rows
        required = [row for row in rows.values() if row['required']]
        metric = context['calibrated']
        ready = all(row.get('pose_stable') if metric else row['stable'] for row in required)
        # Widely spread, non-collinear table anchors constrain the reference image.
        table = [row for row in required if row['group'] == 'table']
        spread_ok = False
        if all('corners' in row for row in table):
            centers = np.float32([np.mean(row['corners'], axis=0) for row in table])
            spread_ok = cv2.contourArea(cv2.convexHull(centers)) >= width * height * .01
        ready = bool(ready and spread_ok)
        report = dict(status='READY_TO_CAPTURE' if ready else 'SETUP_INCOMPLETE', mode='metric' if metric else 'image',
                      can_capture=ready, all_geometry_matched=False, table_spread_ok=spread_ok,
                      missing_ids=[row['id'] for row in required if not row['visible']], rows=list(rows.values()),
                      camera_ready=False, robot_ready=False, cloth_ready=False, reference_integrity=None,
                      table_ready=all(row['stable'] for row in table), next_step='布置硬质桌面基准、底座码和桌布四角码，保持全部清晰可见')
        if self.baseline:
            self._compare(report, rows, camera_pose, metric)
        self.report = report

    def _compare(self, report, rows, camera_pose, metric):
        baseline = self.baseline
        cfg = self.layout
        for row in rows.values():
            saved = baseline['markers'].get(str(row['id']))
            row['matched'] = False
            if not saved or not row.get('stable'):
                continue
            pixels = np.asarray(row['corners']) - np.asarray(saved['corners'])
            row['pixel_error'] = float(np.sqrt(np.mean(np.sum(pixels ** 2, axis=1))))
            row['pixel_delta_to_goal'] = (-pixels.mean(axis=0)).tolist()
            if metric:
                if not row.get('pose_stable') or 'T_root_marker' not in row:
                    continue
                error = pose_error(np.array(row['T_root_marker']), np.array(saved['T_root_marker']))
                row['error'] = error
                row['matched'] = error['distance_mm'] <= cfg['position_tolerance_mm'] and error['rotation_deg'] <= cfg['rotation_tolerance_deg']
            else:
                row['matched'] = row['pixel_error'] <= cfg['image_tolerance_px']
        table = [r for r in rows.values() if r['required'] and r['group'] == 'table']
        pixel_camera_match = all(r.get('pixel_error', float('inf')) <= cfg['image_tolerance_px'] and r['stable'] for r in table)
        integrity = None
        camera_error = None
        if metric:
            integrity = all(r.get('pose_stable') and r.get('error', {}).get('distance_mm', float('inf')) <= cfg['table_integrity_mm'] and r.get('error', {}).get('rotation_deg', float('inf')) <= cfg['table_integrity_deg'] for r in table)
            if camera_pose is not None:
                camera_error = pose_error(np.asarray(camera_pose), np.array(baseline['T_root_camera']))
            camera_ready = bool(integrity and pixel_camera_match and camera_error and camera_error['distance_mm'] <= cfg['position_tolerance_mm'] and camera_error['rotation_deg'] <= cfg['rotation_tolerance_deg'])
        else:
            camera_ready = pixel_camera_match
        group_ok = lambda group: all(r.get('matched', False) for r in rows.values() if r['required'] and r['group'] == group)
        robot_ready = bool(camera_ready and group_ok('robot'))
        cloth_ready = bool(robot_ready and group_ok('cloth'))
        report.update(status='RESTORING', camera_ready=camera_ready, robot_ready=robot_ready, cloth_ready=cloth_ready,
                      reference_integrity=integrity, camera_error=camera_error,
                      all_geometry_matched=cloth_ready, active_baseline=baseline['id'])
        if not report['table_ready']:
            step = '先找齐并稳定看到硬质桌面上的 ID 10/11/12'
        elif metric and not integrity:
            step = '桌面基准间关系不一致或姿态不可靠：检查基准是否松动、内参与识别质量'
        elif not camera_ready:
            step = '先调整相机，使桌面三枚标记重合于青色目标框'
        elif not robot_ready:
            step = '相机已复位：手动恢复机械臂固定底座位置，再检查机器人回零/关节参考姿态'
        elif not cloth_ready:
            step = '底座标记已对齐：调整桌布四角，铺平后再次核对全部标记'
        else:
            step = '所配置的必需标记已对齐；还需人工核对桌面水平、机器人关节、桌布褶皱、照明和任务物品'
        report['next_step'] = step

    def save(self, raw, label, notes, mounts_checked, k, d, intrinsics_metadata=None, device_settings=None):
        if not mounts_checked:
            raise ValueError('请确认桌面基准固定在硬质台面、底座码固定在非活动底座，搬迁中均不拆码')
        if not self.report.get('can_capture'):
            raise ValueError('所有必需标记需完整可见且静止约1秒；三枚桌面码应分散、不共线。公制模式还需位姿可靠。')
        if self.last_time is None or time.monotonic() - self.last_time > 1:
            raise ValueError('实时数据已过期，不能建立基准')
        if not isinstance(notes, str) or len(notes) > 6000 or not isinstance(label, str) or len(label) > 120:
            raise ValueError('记录名称或备注过长')
        now = datetime.now(timezone.utc)
        identifier = now.strftime('%Y%m%d_%H%M%S_') + secrets.token_hex(4)
        directory = self.data / 'baselines' / identifier
        directory.mkdir(parents=True, exist_ok=False)
        metric = self.context['calibrated']
        root_id = self.layout['root_id']
        root_history = self.histories[root_id]
        camera_pose = mean_transform([inverse(x[2]) for x in root_history]) if metric else None
        markers = {}
        for spec in self.layout['markers']:
            row = self.latest[spec['id']]
            if not (row.get('pose_stable') if metric else row.get('stable')):
                continue
            item = dict(corners=row['mean_corners'], size_mm=spec['size_mm'], name=spec['name'], group=spec['group'])
            if metric:
                # Average simultaneous relative transforms: camera jitter must cancel.
                root_by_time = {x[0]: x[2] for x in root_history}
                relative = [inverse(root_by_time[x[0]]) @ x[2] for x in self.histories[spec['id']] if x[0] in root_by_time and root_by_time[x[0]] is not None and x[2] is not None]
                item['T_root_marker'] = mean_transform(relative).tolist()
            markers[str(spec['id'])] = item
        manifest = dict(schema_version=1, ready_for_restore=True, id=identifier, created_at=now.isoformat(),
                        label=label.strip() or '搬迁前环境', notes=notes, mode='metric' if metric else 'image',
                        context=compatible_context(self.context), layout_hash=self.config_hash, root_id=root_id,
                        markers=markers, T_root_camera=camera_pose.tolist() if metric else None,
                        verified_scope='configured visible fiducials only; no robot actuation or joint-state verification',
                        anchor_mounts_operator_checked=True, transform_convention='T_a_b maps b into a, translation in metres')
        manifest['device_settings'] = device_settings or {}
        if not cv2.imwrite(str(directory / 'reference.jpg'), raw):
            raise ValueError('参考照片保存失败')
        atomic_json(directory / 'environment_layout.json', self.layout)
        if metric:
            intr = dict(intrinsics_metadata or {})
            intr.update(image_size=self.context['image_size'], camera_matrix=k.tolist(), dist_coeffs=d.tolist(),
                        camera_model='opencv_pinhole', camera=self.context['camera'])
            atomic_json(directory / 'camera_intrinsics.json', intr)
        atomic_json(directory / 'manifest.json', manifest)
        self.load(identifier)
        return identifier

    def overlay_frame(self, frame):
        if self.baseline and self.overlay and self.baseline_image is not None:
            frame[:] = cv2.addWeighted(frame, .65, self.baseline_image, .35, 0)
        if self.baseline:
            for marker_id, saved in self.baseline['markers'].items():
                pts = np.int32(saved['corners'])
                cv2.polylines(frame, [pts], True, (255, 220, 0), 2)
                cv2.putText(frame, 'REF ' + marker_id, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 220, 0), 1)

    def export(self, identifier):
        identifier = validate_id(identifier)
        directory = self.data / 'baselines' / identifier
        if not (directory / 'manifest.json').is_file():
            raise ValueError('环境记录不存在')
        target = self.data / 'bundles' / (identifier + '.zip')
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in ['manifest.json', 'reference.jpg', 'environment_layout.json', 'camera_intrinsics.json']:
                path = directory / name
                if path.is_file():
                    archive.write(path, 'baselines/' + identifier + '/' + name)
        return target

    def snapshot(self, fresh=True):
        report = self.report.copy()
        if not fresh:
            report.update(status='STALE', can_capture=False, table_ready=False, camera_ready=False,
                          robot_ready=False, cloth_ready=False, all_geometry_matched=False, rows=[],
                          camera_error=None, reference_integrity=None, next_step='实时数据已过期，不能判定恢复完成')
        report.update(layout=self.layout, baseline=None if not self.baseline else {k: self.baseline[k] for k in ('id', 'label', 'created_at', 'mode', 'notes')},
                      overlay=self.overlay, load_error=self.load_error)
        return report
