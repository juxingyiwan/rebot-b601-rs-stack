"""Angle between two image-space lines, not a 3D camera attitude estimate."""
import numpy as np


def pair_line_angle(current, reference, approximate=False, min_separation_px=40.):
    current = np.asarray(current, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if current.shape != (2,4,2) or reference.shape != (2,4,2) or not np.isfinite(current).all() or not np.isfinite(reference).all():
        return dict(valid=False, reason='两处中心坐标无效')
    current_vector = current.mean(axis=1)[1]-current.mean(axis=1)[0]
    reference_vector = reference.mean(axis=1)[1]-reference.mean(axis=1)[0]
    lengths = np.linalg.norm(current_vector), np.linalg.norm(reference_vector)
    if min(lengths) < min_separation_px:
        return dict(valid=False, reason='两处中心距离太近，暂不显示角度')
    # y points down in raw images, so positive atan2 is clockwise on screen.
    cross = reference_vector[0]*current_vector[1]-reference_vector[1]*current_vector[0]
    dot = np.dot(reference_vector, current_vector)
    degrees = float(np.degrees(np.arctan2(cross, dot)))
    # Identical printed IDs do not give an oriented baseline. Report the nearest
    # line angle modulo 180 degrees, invariant to an A/B detection-order swap.
    degrees = (degrees+90.) % 180.-90.
    if abs(degrees) < 1e-9:
        degrees = 0.
    return dict(valid=True, deviation_deg=degrees, correction_deg=-degrees,
                basis='two_tag_center_line', period_deg=180, approximate=bool(approximate),
                reference_separation_px=float(lengths[1]), current_separation_px=float(lengths[0]))
