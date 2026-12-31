"""Two fixed tag outlines in raw image pixels; no registration or moving origin."""
from collections import deque
import cv2
import numpy as np
from tag_comparison import compare_corners, CURRENT, REFERENCE
from partial_tag_tracking import PartialTagTracking
from image_angle import pair_line_angle

IMAGE_MIN_EDGE_PX = 12.0


def scaled_min_edge_px(min_edge_px, width, height, floor_px=8.0):
    """Scale 1280x720 min_edge_px proportionally for lower capture resolutions."""
    base = float(min_edge_px)
    scale = min(width / 1280.0, height / 720.0)
    return min(base, max(float(floor_px), base * scale))


def validate_pair(corners, image_size):
    points = np.asarray(corners, dtype=float)
    if points.shape != (2, 4, 2) or not np.isfinite(points).all():
        raise ValueError('双码参考必须包含两个码的完整四角坐标')
    w, h = image_size
    if (points[..., 0] < -w).any() or (points[..., 0] > 2*w).any() or (points[..., 1] < -h).any() or (points[..., 1] > 2*h).any():
        raise ValueError('参考角点超出可用范围')
    for p in points:
        if abs(cv2.contourArea(p.astype(np.float32))) < 4 or not cv2.isContourConvex(p.astype(np.float32)):
            raise ValueError('参考角点不是有效四边形')
        visible, _ = cv2.intersectConvexConvex(p.astype(np.float32), np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32))
        if visible < 4:
            raise ValueError('参考框必须有可见部分')
    if np.linalg.norm(points[0].mean(axis=0)-points[1].mean(axis=0)) < 4:
        raise ValueError('两个参考位置不能相同')
    return points.copy()


def associate_pair(current, reference):
    """Try both identities without translating, rotating, or rescaling pixels."""
    current, reference = np.asarray(current, float), np.asarray(reference, float)
    direct = float(np.sqrt(np.mean(np.sum((current-reference)**2, axis=2))))
    swapped = float(np.sqrt(np.mean(np.sum((current[::-1]-reference)**2, axis=2))))
    return (current.copy() if direct <= swapped else current[::-1].copy()), abs(direct-swapped) <= 1.


def outline(frame, points, color, label, dashed=False):
    p = np.asarray(points, dtype=float)
    if dashed:
        for start, end in zip(p, np.roll(p, -1, axis=0)):
            length = float(np.linalg.norm(end-start))
            for offset in np.arange(0, length, 10):
                a = start+(end-start)*offset/max(length, 1)
                b = start+(end-start)*min(offset+6, length)/max(length, 1)
                cv2.line(frame, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 2, cv2.LINE_AA)
    else:
        cv2.polylines(frame, [np.rint(p).astype(np.int32)], True, color, 2, cv2.LINE_AA)
    center = tuple(np.rint(p.mean(axis=0)).astype(int))
    cv2.drawMarker(frame, center, color, cv2.MARKER_TILTED_CROSS if dashed else cv2.MARKER_CROSS, 12, 1)
    if label:
        x = max(2, min(frame.shape[1]-110, int(p[:, 0].min())))
        y = max(17, int(p[:, 1].min())-7) if dashed else min(frame.shape[0]-5, int(p[:, 1].max())+18)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (15, 20, 25), 4, cv2.LINE_AA)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)


class PairImageReference:
    def __init__(self, min_edge_px=IMAGE_MIN_EDGE_PX, tolerance_px=3):
        self.min_edge_px = min_edge_px
        self.tolerance_px = tolerance_px
        self.history = deque(maxlen=12)
        self.partial = PartialTagTracking()
        self.reset()

    def reset(self):
        self.history.clear()
        self.previous = None
        self.last_time = None
        self._last_geometry = None
        self.partial.reset()

    def reference_for_capture(self):
        if len(self.history) != self.history.maxlen:
            raise ValueError('请等待两张码同时稳定')
        return np.mean([item[1] for item in self.history], axis=0).tolist()

    def _order_by_previous_or_canonical(self, points):
        if self.previous is not None:
            ordered, prev_ambiguous = associate_pair(points, self.previous)
            if not prev_ambiguous:
                return ordered
            self.history.clear()
        order = sorted(range(2), key=lambda i: tuple(points[i].mean(axis=0)))
        return points[order]

    def _update_history(self, points, now):
        if self.last_time is None or now-self.last_time > .4:
            self.history.clear()
        self.history.append((now, points.copy()))
        self.last_time = now
        self.previous = points.copy()
        mean = np.mean([item[1] for item in self.history], axis=0)
        # Every tag must be stable, not only the average of both.
        jitter = max(float(np.sqrt(np.mean(np.sum((item[1]-mean)**2, axis=2), axis=1)).max()) for item in self.history)
        stable = len(self.history) == self.history.maxlen and now-self.history[0][0] >= .35 and jitter <= 1.2
        return jitter, bool(stable)

    def process(self, frame, corners, ids, tag_id, now, reference=None, geometry='corners'):
        if self._last_geometry is not None and self._last_geometry != geometry:
            self.history.clear()
            self.previous = None
            self.last_time = None
            self.partial.reset()
        self._last_geometry = geometry
        found = [] if ids is None else np.asarray(ids).reshape(-1).tolist()
        current = [np.asarray(corners[i], float).reshape(4, 2) for i, value in enumerate(found) if value == tag_id]
        current, estimated = self.partial.update(frame, current, now)
        if geometry == 'bounds':
            h, w = frame.shape[:2]
            current = [np.array([[max(0,p[:,0].min()),max(0,p[:,1].min())],
                                 [min(w-1,p[:,0].max()),max(0,p[:,1].min())],
                                 [min(w-1,p[:,0].max()),min(h-1,p[:,1].max())],
                                 [max(0,p[:,0].min()),min(h-1,p[:,1].max())]]) for p in current]
        reference = None if reference is None else np.asarray(reference, float)
        state = dict(status='PAIR_TRACKING', valid=False, stable=False, can_record=False, matched=False, image_matched=False,
                     detected_ids=found, pair_count=len(current), current_markers=[p.tolist() for p in current],
                     estimated=bool(any(estimated)), decoded_count=found.count(tag_id))
        reason = None
        if len(current) != 2:
            reason = 'PAIR_INCOMPLETE' if len(current) < 2 else 'PAIR_EXTRA_TAGS'
        else:
            points = np.array(current)
            h, w = frame.shape[:2]
            min_edge = float(np.linalg.norm(points-np.roll(points, -1, axis=1), axis=2).min())
            req_edge = float(scaled_min_edge_px(self.min_edge_px, w, h))
            state['quality'] = {'min_edge_px': min_edge, 'required_min_edge_px': req_edge}
            if min_edge < req_edge:
                reason = 'PAIR_TOO_SMALL'
            else:
                if reference is not None:
                    ref_points, ref_ambiguous = associate_pair(points, reference)
                else:
                    ref_points, ref_ambiguous = points, False
                if ref_ambiguous:
                    # Alignment against the old reference is ambiguous, so do not mark valid/matched,
                    # but still stabilize current markers so the user can record a brand-new reference.
                    points = self._order_by_previous_or_canonical(points)
                    jitter, capture_stable = self._update_history(points, now)
                    current = list(points)
                    state.update(status='PAIR_AMBIGUOUS', valid=False, stable=False,
                                 can_record=capture_stable, current_markers=points.tolist(),
                                 jitter={'corners_px': jitter})
                else:
                    if reference is not None:
                        points = ref_points
                        if self.previous is not None:
                            direct_prev = float(np.sum((points-self.previous)**2))
                            swapped_prev = float(np.sum((points[::-1]-self.previous)**2))
                            if swapped_prev + 1e-6 < direct_prev:
                                self.history.clear()
                    else:
                        points = self._order_by_previous_or_canonical(points)
                    jitter, stable = self._update_history(points, now)
                    current = list(points)
                    state.update(valid=True, stable=stable, can_record=stable,
                                 current_markers=points.tolist(), jitter={'corners_px': jitter})
                    if reference is not None:
                        comparisons = [dict(label=label, **compare_corners(p, r)) for label, p, r in zip('AB', points, reference)]
                        distance = np.linalg.norm(points-reference, axis=2)
                        worst = float(distance.max())
                        state.update(pair_comparison=comparisons, pair_rms_px=float(np.sqrt(np.mean(distance**2))),
                                     worst_corner_px=worst, image_matched=bool(stable and worst <= self.tolerance_px),
                                     image_angle=pair_line_angle(points, reference, approximate=state['estimated'] or geometry=='bounds'))
                    else:
                        state['status'] = 'PAIR_NEEDS_REFERENCE'
        if reason:
            self.history.clear()
            self.previous = None
            self.last_time = None
            state['status'] = reason
        # Always draw the saved pixel coordinates, including missing/invalid detections.
        for i, p in enumerate(current):
            outline(frame, p, CURRENT, 'NOW '+('AB'[i] if state['valid'] else '?'))
        if reference is not None:
            for label, p in zip('AB', reference):
                outline(frame, p, REFERENCE, 'REF '+label, dashed=True)
        return state
