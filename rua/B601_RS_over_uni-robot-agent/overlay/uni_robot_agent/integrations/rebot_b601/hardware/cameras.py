"""Multi-camera USB V4L2 RGB capture with bounded reopen and non-blocking homing safety."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import threading

import numpy as np

from ..config import CamerasConfig, CameraSpec

logger = logging.getLogger(__name__)


class DualUSBCameras:
    """Thread-safe configured USB RGB capture using OpenCV MJPG streams."""

    def __init__(self, cfg: CamerasConfig) -> None:
        self.cfg = cfg
        self._lock = threading.RLock()
        self._caps: dict[str, object] = {}

    def _specs(self) -> dict[str, CameraSpec]:
        return self.cfg.specs()

    def _open_one(self, name: str, spec: CameraSpec):
        import cv2

        cap = cv2.VideoCapture(spec.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Camera {name!r} failed to open: {spec.device}")
        fourcc = cv2.VideoWriter_fourcc(*spec.fourcc)
        cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec.height)
        cap.set(cv2.CAP_PROP_FPS, spec.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _read_sequential(self, name: str, spec: CameraSpec, *, warmup_frames: int) -> np.ndarray:
        import cv2

        for attempt in range(2):
            cap = self._open_one(name, spec)
            try:
                last_bgr = None
                for _ in range(max(1, warmup_frames)):
                    ok, bgr = cap.read()
                    if ok and bgr is not None and bgr.size > 0:
                        last_bgr = bgr
                if last_bgr is not None:
                    if last_bgr.shape[1] != spec.width or last_bgr.shape[0] != spec.height:
                        last_bgr = cv2.resize(last_bgr, (spec.width, spec.height), interpolation=cv2.INTER_AREA)
                    return np.ascontiguousarray(cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB))
                if attempt == 0:
                    logger.warning("Camera %s sequential read failed; attempting bounded reopen", name)
            finally:
                try:
                    cap.release()
                except Exception as exc:
                    logger.warning("Camera %s release error: %s", name, exc)
        raise RuntimeError(f"Camera {name!r} failed to deliver a valid frame")

    def open(self) -> None:
        with self._lock:
            if self.cfg.capture_mode == "sequential":
                for name, spec in self._specs().items():
                    self._read_sequential(name, spec, warmup_frames=1)
                return
            for name, spec in self._specs().items():
                if name not in self._caps:
                    self._caps[name] = self._open_one(name, spec)

    def _read_one(self, name: str, spec: CameraSpec) -> np.ndarray:
        import cv2

        cap = self._caps.get(name)
        if cap is None:
            cap = self._open_one(name, spec)
            self._caps[name] = cap

        for attempt in range(2):
            ok, bgr = cap.read()
            if ok and bgr is not None and bgr.size > 0:
                if bgr.shape[1] != spec.width or bgr.shape[0] != spec.height:
                    bgr = cv2.resize(bgr, (spec.width, spec.height), interpolation=cv2.INTER_AREA)
                return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if attempt == 0:
                logger.warning("Camera %s read failed; attempting bounded reopen", name)
                try:
                    cap.release()
                except Exception:
                    pass
                cap = self._open_one(name, spec)
                self._caps[name] = cap
        raise RuntimeError(f"Camera {name!r} failed to deliver a valid frame")

    def capture(self, names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        specs = self._specs()
        selected = tuple(specs) if names is None else tuple(names)
        for name in selected:
            if name not in specs:
                raise ValueError(f"Unknown camera: {name}")
        with self._lock:
            if self.cfg.capture_mode == "sequential":
                return {
                    name: self._read_sequential(
                        name, specs[name], warmup_frames=self.cfg.sequential_warmup_frames
                    )
                    for name in selected
                }
            if not self._caps:
                self.open()
            return {name: self._read_one(name, specs[name]) for name in selected}

    def close(self) -> None:
        with self._lock:
            for name, cap in list(self._caps.items()):
                try:
                    cap.release()
                except Exception as exc:
                    logger.warning("Camera %s release error: %s", name, exc)
            self._caps.clear()
