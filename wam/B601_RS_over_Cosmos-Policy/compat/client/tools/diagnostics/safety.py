import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
"""Bounds for a supervised short test in physical motor coordinates."""
import numpy as np
from wire import JOINTS


class ActionGuard:
    def __init__(self, config, initial, speed=2.0, excursion=3.0):
        self.directions = np.array([config.joint_directions[k] for k in JOINTS], dtype=float)
        self.limits = np.array([config.joint_limits[k] for k in JOINTS], dtype=float)
        self.initial = np.asarray(initial, dtype=float)
        if self.initial.shape != (7,) or not np.isfinite(self.initial).all():
            raise ValueError("Missing initial physical state")
        self.previous = np.clip(self.initial, *self.limits.T)
        self.speed, self.excursion = speed, excursion

    def apply(self, raw_action, observed, dt):
        raw, observed = np.asarray(raw_action), np.asarray(observed)
        if (raw.shape != (7,) or observed.shape != (7,) or not np.isfinite(raw).all()
                or not np.isfinite(observed).all() or not (np.isfinite(dt) and dt > 0)):
            raise ValueError("Invalid command, feedback, or control interval")
        if np.max(np.abs(observed[:6] - self.initial[:6])) > self.excursion + 2:
            raise ValueError("Arm left the short-test envelope")
        physical_raw = raw * self.directions
        target = np.clip(physical_raw, *self.limits.T)
        target[:6] = np.clip(target[:6], self.initial[:6] - self.excursion, self.initial[:6] + self.excursion)
        # First connection test holds the gripper; grasping is a subsequent run.
        target[6] = self.previous[6]
        eff_dt = min(float(dt), 0.15)
        target = np.clip(target, self.previous-self.speed*eff_dt, self.previous+self.speed*eff_dt)
        self.previous = target
        commands = target / self.directions
        return dict(zip((k+".pos" for k in JOINTS), commands.tolist())), {
            "raw_physical": physical_raw.tolist(), "limited_physical": target.tolist(),
            "clipped": (np.abs(target-physical_raw) > 1e-5).tolist()}
