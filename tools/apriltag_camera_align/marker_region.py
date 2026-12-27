"""Explicit image-region selection for multiple copies of the same tag ID."""
import numpy as np


class MarkerRegion:
    def __init__(self, require_selection=False):
        self.require_selection = require_selection
        self.clear()

    def clear(self):
        self.roi = None
        self.last_points = None
        self.last_seen = None
        self.lost = False
        self.selection_required = self.require_selection

    def set(self, roi):
        values = np.asarray(roi, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError('选区需要有效的画面坐标')
        x0, y0, x1, y1 = values
        if x1 - x0 < .015 or y1 - y0 < .015:
            raise ValueError('选区太小，请框住完整标记并留一些移动余量')
        self.clear()
        self.roi = values.tolist()

    def choose(self, corners, ids, target, width, height, now):
        found = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
        candidates = [np.asarray(corners[i], dtype=float).reshape(4, 2) for i, marker_id in enumerate(found) if marker_id == target]
        if self.roi is None:
            if len(candidates) > 1:
                self.selection_required = True
            if self.selection_required:
                return None, 'DUPLICATE_ID', found
            if len(candidates) != 1:
                return None, 'DUPLICATE_ID' if len(candidates) > 1 else 'TAG_NOT_FOUND', found
            return candidates[0], '', found
        if self.lost:
            return None, 'SELECTED_TAG_LOST', found
        x0, y0, x1, y1 = np.asarray(self.roi) * [width, height, width, height]
        candidates = [p for p in candidates if (p[:, 0] >= x0).all() and (p[:, 0] <= x1).all() and (p[:, 1] >= y0).all() and (p[:, 1] <= y1).all()]
        if len(candidates) != 1:
            if self.last_seen is not None and (len(candidates) > 1 or now - self.last_seen > .4):
                self.lost = True
            return None, 'DUPLICATE_ID' if len(candidates) > 1 else 'SELECTED_TAG_LOST', found
        points = candidates[0]
        if self.last_points is not None:
            edge = np.linalg.norm(self.last_points - np.roll(self.last_points, -1, axis=0), axis=1).min()
            jump = np.linalg.norm(points.mean(axis=0) - self.last_points.mean(axis=0))
            if now - self.last_seen > .4 or jump > max(12., edge * .8):
                self.lost = True
                return None, 'SELECTED_TAG_LOST', found
        self.last_points = points.copy()
        self.last_seen = now
        return points, '', found

    def snapshot(self):
        return {'roi': self.roi, 'reselect_required': self.lost, 'selection_required': self.selection_required}
