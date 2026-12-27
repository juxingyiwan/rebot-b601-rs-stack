"""Image-space comparison; does not estimate physical camera displacement."""
import cv2
import numpy as np

CURRENT = (0, 165, 255)  # orange
REFERENCE = (255, 220, 0)  # cyan


def compare_corners(current, reference):
    current = np.asarray(current, dtype=float).reshape(4, 2)
    reference = np.asarray(reference, dtype=float).reshape(4, 2)
    current_edge = current[1] - current[0]
    reference_edge = reference[1] - reference[0]
    rotation = np.degrees(np.arctan2(reference_edge[1], reference_edge[0]) - np.arctan2(current_edge[1], current_edge[0]))
    rotation = (rotation + 180) % 360 - 180
    current_size = np.linalg.norm(current - np.roll(current, -1, axis=0), axis=1).mean()
    reference_size = np.linalg.norm(reference - np.roll(reference, -1, axis=0), axis=1).mean()
    return dict(delta_to_reference_px=(reference.mean(axis=0) - current.mean(axis=0)).tolist(),
                current_center_px=current.mean(axis=0).tolist(), reference_center_px=reference.mean(axis=0).tolist(),
                rotation_to_reference_image_deg=float(rotation), current_scale_percent=float(100 * current_size / reference_size),
                rms_px=float(np.sqrt(np.mean(np.sum((current - reference) ** 2, axis=1)))))


def draw_comparison(frame, current, reference=None):
    current = np.asarray(current, dtype=float).reshape(4, 2)
    cv2.polylines(frame, [current.astype(np.int32)], True, CURRENT, 2, cv2.LINE_AA)
    center = np.rint(current.mean(axis=0)).astype(int)
    cv2.drawMarker(frame, tuple(center), CURRENT, cv2.MARKER_CROSS, 10, 2)
    if reference is not None:
        reference = np.asarray(reference, dtype=float).reshape(4, 2)
        for start, end in zip(reference, np.roll(reference, -1, axis=0)):
            length = np.linalg.norm(end - start)
            for offset in np.arange(0, length, 10):
                a = start + (end - start) * offset / max(length, 1)
                b = start + (end - start) * min(offset + 6, length) / max(length, 1)
                cv2.line(frame, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), REFERENCE, 2, cv2.LINE_AA)
        target = np.rint(reference.mean(axis=0)).astype(int)
        cv2.drawMarker(frame, tuple(target), REFERENCE, cv2.MARKER_TILTED_CROSS, 12, 2)
        if np.linalg.norm(target - center) > 4:
            cv2.arrowedLine(frame, tuple(center), tuple(target), REFERENCE, 2, cv2.LINE_AA, tipLength=.2)
