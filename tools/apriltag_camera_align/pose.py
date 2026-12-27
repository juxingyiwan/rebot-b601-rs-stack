"""Pose convention: T_a_b maps coordinates in frame b into frame a. Units: m."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def object_points(size_m):
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def transform(rvec, tvec):
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
    t[:3, 3] = np.asarray(tvec).reshape(3)
    return t


def inverse(t):
    result = np.eye(4)
    result[:3, :3] = t[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ t[:3, 3]
    return result


def rotation_degrees(r):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(r)[0])))


def rpy_degrees(r):
    """R = Rz(yaw) Ry(pitch) Rx(roll), degrees, fixed Tag axes."""
    sy = np.hypot(r[0, 0], r[1, 0])
    if sy > 1e-8:
        angles = [np.arctan2(r[2, 1], r[2, 2]), np.arctan2(-r[2, 0], sy), np.arctan2(r[1, 0], r[0, 0])]
    else:
        angles = [np.arctan2(-r[1, 2], r[1, 1]), np.arctan2(-r[2, 0], sy), 0.]
    return np.degrees(angles).tolist()


def from_rpy(degrees):
    x, y, z = np.radians(degrees)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def mean_transform(ts):
    out = np.eye(4)
    u, _, vt = np.linalg.svd(np.mean([t[:3, :3] for t in ts], axis=0))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)
    out[:3, :3] = u @ correction @ vt
    out[:3, 3] = np.mean([t[:3, 3] for t in ts], axis=0)
    return out


def pose_error(current, target):
    delta_rotation = target[:3, :3] @ current[:3, :3].T
    delta = (target[:3, 3] - current[:3, 3]) * 1000
    return dict(translation_mm=delta.tolist(), distance_mm=float(np.linalg.norm(delta)),
                rotation_deg=rotation_degrees(delta_rotation),
                rotation_vector_tag_deg=np.degrees(cv2.Rodrigues(delta_rotation)[0].reshape(3)).tolist())


def intrinsics(path, width, height, hfov=70):
    if path and Path(path).exists():
        data = json.loads(Path(path).read_text())
        if data.get('camera_model', 'opencv_pinhole') not in ('opencv_pinhole', 'pinhole') or data.get('distortion_model') in ('equidistant', 'fisheye'):
            raise ValueError('需要 OpenCV 针孔内参，不能直接使用鱼眼模型')
        if data.get('image_size') != [width, height]:
            raise ValueError(f"内参分辨率 {data.get('image_size')} 与实际画面 {[width, height]} 不同；请使用相同模式重新标定")
        k = np.asarray(data['camera_matrix'], np.float64)
        d = np.asarray(data['dist_coeffs'], np.float64).reshape(-1)
        if k.shape != (3, 3) or d.size not in (4, 5, 8, 12, 14) or not np.isfinite(k).all() or not np.isfinite(d).all():
            raise ValueError('内参格式错误')
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
            raise ValueError('内参矩阵不是有效的针孔模型')
        calibrated = True
    else:
        fx = width / (2 * np.tan(np.radians(hfov) / 2))
        k = np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1]], np.float64)
        d = np.zeros(5)
        calibrated = False
    fingerprint = hashlib.sha256(k.tobytes() + d.tobytes()).hexdigest()[:16]
    return k, d, calibrated, fingerprint


def estimate(corners, size_m, k, d, min_edge=28, max_reprojection=2.0):
    corners = np.asarray(corners, np.float64).reshape(4, 2)
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    quality = {'min_edge_px': float(edges.min())}
    if edges.min() < min_edge:
        return None, quality, 'TAG_TOO_SMALL'
    obj = object_points(size_m)
    result = cv2.solvePnPGeneric(obj, corners, k, d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    candidates = []
    for rv, tv in zip(result[1], result[2]):
        if not np.isfinite(rv).all() or not np.isfinite(tv).all():
            continue
        # Refine both hypotheses. IPPE's Rodrigues conversion can be unstable at
        # an exactly front-facing square (rotation close to pi).
        rv, tv = cv2.solvePnPRefineLM(obj, corners, k, d, rv.copy(), tv.copy())
        t = transform(rv, tv)
        depths = (obj @ t[:3, :3].T + t[:3, 3])[:, 2]
        if depths.min() <= 0 or inverse(t)[2, 3] <= 0:
            continue
        projected = cv2.projectPoints(obj, rv, tv, k, d)[0].reshape(4, 2)
        error = float(np.sqrt(np.mean(np.sum((projected - corners) ** 2, axis=1))))
        candidates.append((error, t))
    candidates.sort(key=lambda x: x[0])
    if not candidates:
        return None, quality, 'POSE_FAILED'
    best, t = candidates[0]
    quality['reprojection_px'] = best
    if best > max_reprojection:
        return None, quality, 'REPROJECTION_HIGH'
    if len(candidates) > 1:
        gap = candidates[1][0] - best
        angle = rotation_degrees(t[:3, :3] @ candidates[1][1][:3, :3].T)
        quality.update(ambiguity_gap_px=float(gap), alternative_angle_deg=angle)
        if gap < .10 and angle > 10:
            return None, quality, 'POSE_AMBIGUOUS'
    return t, quality, 'TRACKING'


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)
