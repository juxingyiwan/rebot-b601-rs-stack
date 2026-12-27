"""Browser-operated ChArUco calibration. Board dimensions must match the print."""
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from pose import atomic_json


class Calibrator:
    def __init__(self, squares_x=5, squares_y=7, square_mm=30, marker_mm=22,
                 dictionary='DICT_4X4_50', legacy=False):
        if squares_x < 3 or squares_y < 3 or not 0 < marker_mm < square_mm:
            raise ValueError('ChArUco 棋盘参数无效')
        if not hasattr(cv2.aruco, dictionary):
            raise ValueError('未知 ChArUco 字典')
        self.spec = dict(squares_x=squares_x, squares_y=squares_y, square_mm=square_mm,
                         marker_mm=marker_mm, dictionary=dictionary, legacy=legacy)
        self.board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_mm / 1000,
                                           marker_mm / 1000, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
        self.board.setLegacyPattern(legacy)
        self.detector = cv2.aruco.CharucoDetector(self.board)
        self.samples = []
        self.latest = None
        self.image_size = None
        self.session = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

    def detect(self, image):
        corners, ids, _, _ = self.detector.detectBoard(image)
        self.latest = None if ids is None or len(ids) < 8 else (corners, ids)
        if corners is not None and ids is not None:
            cv2.aruco.drawDetectedCornersCharuco(image, corners, ids)
        return 0 if ids is None else len(ids)

    def capture(self, raw, directory):
        if self.latest is None:
            raise ValueError('需要至少 8 个 ChArUco 内角点；单个 AprilTag 不是内参标定板')
        corners, ids = self.latest
        size = (raw.shape[1], raw.shape[0])
        if self.image_size is not None and size != self.image_size:
            raise ValueError('标定采集中分辨率改变，请重新开始')
        ids = ids.reshape(-1)
        points = corners.reshape(-1, 2)
        for old in self.samples:
            common, ia, ib = np.intersect1d(ids, old['ids'], return_indices=True)
            if len(common) >= 8 and np.sqrt(np.mean(np.sum((points[ia] - old['points'][ib]) ** 2, axis=1))) < .035 * min(size):
                raise ValueError('与已有样本太相似，请改变棋盘位置、距离或倾角后再采集')
        self.image_size = size
        self.samples.append(dict(ids=ids.copy(), points=points.copy()))
        directory = Path(directory) / self.session
        directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(directory / f'{len(self.samples):03d}.jpg'), raw)
        atomic_json(directory / 'board.json', self.spec)
        np.savez(directory / f'{len(self.samples):03d}.npz', ids=ids, points=points)
        return len(self.samples)

    def solve(self, camera):
        if len(self.samples) < 15:
            raise ValueError(f'至少采集 15 个不同视角，目前 {len(self.samples)} 个；建议 20–30 个')
        w, h = self.image_size
        centers = np.array([s['points'].mean(axis=0) for s in self.samples])
        cells = {(min(2, int(x / w * 3)), min(2, int(y / h * 3))) for x, y in centers}
        areas = [float(np.prod(np.ptp(s['points'], axis=0))) for s in self.samples]
        if len(cells) < 4 or max(areas) / max(min(areas), 1) < 1.6:
            raise ValueError('覆盖不足：棋盘中心需覆盖画面至少 4 个九宫格区域，并改变拍摄距离')
        objects, images = [], []
        board_points = self.board.getChessboardCorners()
        for sample in self.samples:
            objects.append(board_points[sample['ids']].astype(np.float32))
            images.append(sample['points'].astype(np.float32))
        rms, k, d, rvecs, tvecs = cv2.calibrateCamera(objects, images, (w, h), None, None)
        per_view = []
        normals = []
        for obj, img, rv, tv in zip(objects, images, rvecs, tvecs):
            projected = cv2.projectPoints(obj, rv, tv, k, d)[0].reshape(-1, 2)
            per_view.append(float(np.sqrt(np.mean(np.sum((img - projected) ** 2, axis=1)))))
            normals.append(cv2.Rodrigues(rv)[0][:, 2])
        tilt_span = max(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))) for a in normals for b in normals)
        if not np.isfinite(k).all() or not np.isfinite(d).all() or rms > 1.2 or max(per_view) > 2:
            raise ValueError(f'标定误差过大：RMS={rms:.3f}px，最大单帧={max(per_view):.3f}px；清空并重新采集清晰样本')
        if tilt_span < 12:
            raise ValueError('倾角变化不足：请增加明显的左右、上下倾斜样本')
        if not (.2 * w < k[0, 0] < 5 * w and .2 * w < k[1, 1] < 5 * w and 0 < k[0, 2] < w and 0 < k[1, 2] < h):
            raise ValueError('求得的焦距或主点不合理，请检查棋盘尺寸与采集覆盖')
        return dict(schema_version=1, camera=camera, image_size=[w, h],
                    camera_matrix=k.tolist(), dist_coeffs=d.reshape(-1).tolist(), rms_px=float(rms),
                    per_view_rms_px=per_view, views=len(images), tilt_span_deg=tilt_span,
                    board=self.spec, created_at=datetime.now(timezone.utc).isoformat(),
                    camera_model='opencv_pinhole', note='保持分辨率、对焦、变焦和裁剪模式不变')
