"""Validate recorded commands; leave motion control to the LeRobot driver."""
import math
import numpy as np
from wire import JOINTS


class EpisodeGuard:
    """Preserve the collection action contract, including native joint limits.

    ``sent_physical`` predicts send_action's target, not measured arrival.
    The input commands themselves are never speed-limited or interpolated here.
    """
    def __init__(self, config, initial):
        self.directions = np.array([config.joint_directions[k] for k in JOINTS])
        self.limits = np.array([config.joint_limits[k] for k in JOINTS])
        initial = np.asarray(initial, dtype=float)
        if initial.shape != (7,) or not np.isfinite(initial).all():
            raise ValueError("Invalid initial feedback")
        if getattr(config, 'max_relative_target', None) is not None:
            raise ValueError('Native execution requires the audited max_relative_target=None driver configuration')
        if (self.directions.shape != (7,) or not np.isfinite(self.directions).all()
                or np.any(self.directions == 0) or self.limits.shape != (7, 2)
                or not np.isfinite(self.limits).all() or np.any(self.limits[:, 0] > self.limits[:, 1])):
            raise ValueError('Invalid driver direction/limit configuration')
        # Used only for startup/pause holding. Never alter measured calibration.
        self.previous = np.clip(initial,*self.limits.T)

    def apply(self, raw, observed, dt):
        raw, observed = np.asarray(raw), np.asarray(observed)
        if (raw.shape != (7,) or observed.shape != (7,) or not np.isfinite(raw).all()
                or not np.isfinite(observed).all() or not (math.isfinite(dt) and dt > 0)):
            raise ValueError("Invalid action, feedback, or control interval")
        physical_raw = raw*self.directions
        # Mirror the driver's existing absolute limits for auditing only.
        # Pass the untouched recorded command to send_action below.
        target = np.clip(physical_raw,*self.limits.T)
        self.previous = target.copy()
        return dict(zip((k+'.pos' for k in JOINTS),raw.tolist())), {
            'raw_physical':physical_raw.tolist(),'sent_physical':target.tolist(),
            'target_processing':'lerobot_native', 'clipping_source':'driver_joint_limits',
            'clipped':(np.abs(target-physical_raw)>1e-5).tolist()}


def accept_unfiltered_chunk(result, generation):
    """Keep all model targets; retain pause-generation and numeric validation."""
    if result['generation'] != generation:
        raise ValueError('Response belongs to a previous run/pause generation')
    actions = np.asarray(result['actions'], dtype=float)
    if actions.shape != (16, 7) or not np.isfinite(actions).all():
        raise ValueError('Invalid action chunk')
    return actions.copy()


def accept_chunk(result, now, observed, generation, max_age=30.0):
    """Reject a response from before pause or an expired camera frame."""
    if result['generation'] != generation:
        raise ValueError('Response belongs to a previous run/pause generation')
    age = now-result['captured_monotonic']
    if not -0.5 <= age <= max_age:
        raise ValueError('Inference response expired')
    actions = np.asarray(result['actions'])
    if actions.shape != (16,7) or not np.isfinite(actions).all():
        raise ValueError('Invalid action chunk')
    return actions
