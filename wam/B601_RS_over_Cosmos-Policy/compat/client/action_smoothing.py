"""Retimed model waypoints in physical degrees; no hardware or calibration I/O.

Each segment uses a monotone quintic with zero endpoint velocity/acceleration.
We stop at every original (driver-clipped) waypoint instead of clipping a step
and silently moving on. Limits describe target motion, not measured motor motion.
"""
import math
import numpy as np


class WaypointSmoother:
    def __init__(self, initial, directions, limits, velocity, acceleration):
        self.position = np.asarray(initial, dtype=float).copy()
        self.directions = np.asarray(directions, dtype=float)
        self.limits = np.asarray(limits, dtype=float)
        self.velocity = np.asarray(velocity, dtype=float)
        self.acceleration = np.asarray(acceleration, dtype=float)
        for x in (self.position, self.directions, self.velocity, self.acceleration):
            if x.shape != (7,) or not np.isfinite(x).all():
                raise ValueError('Expected seven finite smoothing values')
        if (np.any(self.directions == 0) or np.any(self.velocity <= 0)
                or np.any(self.acceleration <= 0) or self.limits.shape != (7, 2)
                or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] > self.limits[:, 1])):
            raise ValueError('Invalid smoothing limits/directions')
        if np.any(self.position < self.limits[:, 0]) or np.any(self.position > self.limits[:, 1]):
            raise ValueError('Initial target outside driver limits')
        self.raw = None

    def step(self, raw, dt):
        raw = np.asarray(raw, dtype=float)
        if raw.shape != (7,) or not np.isfinite(raw).all() or not (math.isfinite(dt) and dt > 0):
            raise ValueError('Invalid smoothing target/control interval')
        if self.raw is None:
            self.raw = raw.copy()
            self.start = self.position.copy()
            self.goal = np.clip(raw * self.directions, *self.limits.T)
            self.delta = self.goal - self.start
            # Exact maxima of quintic smoothstep's first and second derivatives.
            self.duration = max(1 / 30, float(np.max(1.875 * np.abs(self.delta) / self.velocity)),
                                float(np.max(np.sqrt((10 / math.sqrt(3)) * np.abs(self.delta) / self.acceleration))))
            self.elapsed = 0.
        elif not np.array_equal(raw, self.raw):
            raise ValueError('Cannot replace an unfinished waypoint')
        eff_dt = min(dt, 0.15)
        self.elapsed = min(self.duration, self.elapsed + eff_dt)
        u = self.elapsed / self.duration
        fraction = u**3 * (10 + u * (-15 + 6 * u))
        done = self.elapsed >= self.duration
        self.position = self.goal.copy() if done else self.start + fraction * self.delta
        info = dict(waypoint_complete=done, segment_fraction=u, segment_duration_s=self.duration,
                    target_velocity_deg_s=(self.delta * (30*u*u*(1-u)**2) / self.duration).tolist(),
                    target_acceleration_deg_s2=(self.delta * (60*u*(1-u)*(1-2*u)) / self.duration**2).tolist(),
                    model_target_clipped=(np.abs(raw*self.directions-self.goal)>1e-5).tolist())
        if done:
            self.raw = None
        return self.position / self.directions, info
