"""Align a prefetched absolute-action chunk to motion actually observed on the arm.

This is spatial prefix matching, not a claim of 30 Hz delay compensation. With
H=16 an inference response may arrive after its whole predicted path was used.
Such a response must trigger a fresh observation instead of replaying the path.
"""
import numpy as np


def _ordered_projection(points, path, tolerance):
    """Project onto a polyline in order, including the interior of its segments."""
    start=path[:-1];delta=path[1:]-start
    weighted_delta=delta/tolerance
    length2=np.sum(weighted_delta**2,axis=1)
    progress=0.;residual=0.
    for point in points:
        first=min(int(np.floor(progress+1e-9)),len(delta)-1)
        indexes=np.arange(first,len(delta))
        denominator=length2[first:]
        fraction=np.divide(np.sum(((point-start[first:])/tolerance)*weighted_delta[first:],axis=1),
                           denominator,out=np.zeros_like(denominator),where=denominator>1e-12)
        lower=np.maximum(0.,progress-indexes)
        fraction=np.clip(fraction,lower,1.)
        projected=start[first:]+fraction[:,None]*delta[first:]
        distances=np.max(np.abs(projected-point)/tolerance,axis=1)
        best=int(np.argmin(distances))
        if distances[best]>1.+1e-7:
            raise ValueError('Measured motion leaves the prefetched path corridor')
        progress=float(indexes[best]+fraction[best]);residual=max(residual,float(distances[best]))
    return progress,residual


def stitch_continuous_chunk(result, now, observed, generation, directions, history, max_age=1.8, corridor_arm_degrees=1.5):
    """Match traversed continuous segments, keeping the model's absolute targets.

    There is no state-offset addition, time extrapolation or guessed next chunk.
    A valid pose between two predicted targets is now representable. The path
    corridor is distinct from the stationary tolerance and motor motion bounds.
    """
    if result['generation']!=generation:raise ValueError('Response belongs to a previous run/pause generation')
    if not 0<=now-result['captured_monotonic']<=max_age:raise ValueError('Inference response expired')
    actions=np.asarray(result['actions'],dtype=float);origin=np.asarray(result['state'],dtype=float)
    observed=np.asarray(observed,dtype=float);directions=np.asarray(directions,dtype=float)
    if (actions.shape!=(16,7) or origin.shape!=(7,) or observed.shape!=(7,) or directions.shape!=(7,)
            or not all(np.isfinite(v).all() for v in (actions,origin,observed,directions)) or np.any(directions==0)):
        raise ValueError('Invalid async action chunk or state')
    tolerance=np.array([1.5]*6+[15.])
    if not 1.5<=corridor_arm_degrees<=5.:raise ValueError('Alignment corridor must be within 1.5..5 physical degrees')
    path_tolerance=np.array([corridor_arm_degrees]*6+[15.])
    sequence=int(result['capture_sequence'])
    recent=[(s,np.asarray(q,dtype=float)) for s,q in history if s>=sequence]
    if not recent or recent[0][0]!=sequence:raise ValueError('Missing feedback history for prefetched action alignment')
    trace=np.vstack([origin]+[q for _,q in recent]+[observed])
    if not np.isfinite(trace).all():raise ValueError('Invalid feedback history')
    drift=float(np.max(np.abs(observed-origin)/tolerance))
    if drift<=1:
        if np.any(np.abs(trace-origin)>tolerance):
            raise ValueError('Arm returned to the old pose after motion; obtain a fresh observation')
        return actions.copy(),dict(skipped_prefix=0,alignment='origin_still_matches',origin_drift_ratio=drift)
    path=np.vstack([origin,actions*directions])
    progress,residual=_ordered_projection(trace,path,path_tolerance)
    segment=min(int(np.floor(progress+1e-8)),len(actions)-1)
    fraction=progress-segment
    endpoint=path[segment]+fraction*(path[segment+1]-path[segment])
    prefix=np.vstack([path[:segment+1],endpoint])
    # Bidirectional matching prevents shortcuts over an unexecuted grasp,
    # release or geometric detour hidden between matching endpoints.
    _ordered_projection(prefix,trace,path_tolerance)
    offset=int(np.floor(progress+1e-8))
    # Repeated already-reached targets at a plateau do not create new progress.
    while offset<len(actions) and np.all(np.abs(path[offset+1]-observed)<=tolerance):
        offset+=1
    if offset==len(actions):raise ValueError('Prefetched path is already consumed; obtain a fresh observation')
    return actions[offset:].copy(),dict(skipped_prefix=offset,alignment='continuous_measured_suffix',
                                        origin_drift_ratio=drift,matched_progress=progress,
                                        matched_pose_error_ratio=residual,corridor_arm_degrees=corridor_arm_degrees)


def stitch_async_chunk(result, now, observed, generation, directions, history, max_age=1.8):
    if result['generation'] != generation:
        raise ValueError('Response belongs to a previous run/pause generation')
    age = now - result['captured_monotonic']
    if not 0 <= age <= max_age:
        raise ValueError('Inference response expired')
    actions = np.asarray(result['actions'], dtype=float)
    origin = np.asarray(result['state'], dtype=float)
    observed = np.asarray(observed, dtype=float)
    directions = np.asarray(directions, dtype=float)
    if (actions.shape != (16, 7) or origin.shape != (7,) or observed.shape != (7,)
            or directions.shape != (7,) or not np.isfinite(actions).all()
            or not np.isfinite(origin).all() or not np.isfinite(observed).all()
            or not np.isfinite(directions).all() or np.any(directions == 0)):
        raise ValueError('Invalid async action chunk or state')
    # Same physical tolerances used by the stationary-response check.
    tolerance = np.array([1.5] * 6 + [15.])
    drift = float(np.max(np.abs(observed - origin) / tolerance))
    sequence = int(result['capture_sequence'])
    recent = [(s, np.asarray(q, dtype=float)) for s, q in history if s >= sequence]
    if not recent or recent[0][0] != sequence:
        raise ValueError('Missing feedback history for prefetched action alignment')
    trace = np.vstack([origin] + [q for _, q in recent] + [observed])
    if drift <= 1:
        if np.any(np.abs(trace-origin)>tolerance):
            raise ValueError('Arm returned to the old pose after motion; obtain a fresh observation')
        return actions.copy(), dict(skipped_prefix=0, alignment='origin_still_matches',
                                    origin_drift_ratio=drift)

    physical = actions * directions
    distances = np.max(np.abs(physical - observed) / tolerance, axis=1)
    nearest = int(np.argmin(distances))
    if distances[nearest] > 1:
        raise ValueError('Prefetched path does not match the current physical pose')
    # Each skipped target must occur, in order, in measured feedback after the
    # request snapshot. Matching just the endpoint could skip a grasp/release.
    cursor = 0
    for point in physical[:nearest + 1]:
        matches = np.flatnonzero(np.all(np.abs(trace[cursor:] - point) <= tolerance, axis=1))
        if not len(matches):
            raise ValueError('Prefetched prefix was not traversed by the actual arm')
        cursor += int(matches[0])
    start = nearest + 1
    if start == len(actions):
        raise ValueError('Prefetched path is already consumed; obtain a fresh observation')
    return actions[start:].copy(), dict(skipped_prefix=start, alignment='measured_path_suffix',
                                        origin_drift_ratio=drift,
                                        matched_pose_error_ratio=float(distances[nearest]))
