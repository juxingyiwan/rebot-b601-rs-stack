"""Continuous, retimed model waypoints in physical motor degrees.

Preserve every driver-clipped curve knot and the final commanded endpoint.
Extend time as required by target speed/acceleration bounds; never fit away a
target to meet a time budget. A completed target is not a measured arrival ACK.
"""
import time
import numpy as np
from action_smoothing import WaypointSmoother


class ChunkSmoother(WaypointSmoother):
    def __init__(self, initial, directions, limits, velocity, acceleration, raw):
        began = time.monotonic()
        super().__init__(initial, directions, limits, velocity, acceleration)
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 7 or not 1 <= len(raw) <= 16 or not np.isfinite(raw).all():
            raise ValueError('Expected one to sixteen finite seven-joint waypoints')
        self.waypoints = raw.copy()
        self.goals = np.clip(raw * self.directions, *self.limits.T)
        self.clipped = np.abs(raw * self.directions - self.goals) > 1e-5
        self.knots = np.vstack([self.position, self.goals])
        delta = np.diff(self.knots, axis=0)
        durations = np.maximum(1 / 30, np.maximum(
            np.max(np.abs(delta) / self.velocity, axis=1),
            np.max(np.sqrt(np.abs(delta) / self.acceleration), axis=1)))
        # Retiming changes neighbouring knot speeds, so recompute the entire
        # prefix. The fallback uniformly dilates time, preserving curve shape.
        for _ in range(32):
            coeff = self._coefficients(delta, durations)
            vmax, amax = self._extrema(coeff, durations)
            factor = np.maximum(np.max(vmax / self.velocity, axis=1),
                                np.sqrt(np.max(amax / self.acceleration, axis=1)))
            if np.max(factor) <= 1 + 1e-10:
                break
            durations *= np.where(factor > 1, factor * 1.002, 1.)
        else:
            coeff = self._coefficients(delta, durations)
            vmax, amax = self._extrema(coeff, durations)
            scale = max(1., float(np.max(vmax / self.velocity)),
                        float(np.sqrt(np.max(amax / self.acceleration)))) * 1.002
            durations *= scale
        self.durations = durations
        self.coeff = self._coefficients(delta, durations)
        vmax, amax = self._extrema(self.coeff, durations)
        if (not np.isfinite(self.coeff).all() or
                np.any(vmax > self.velocity * (1 + 1e-8)) or
                np.any(amax > self.acceleration * (1 + 1e-8))):
            raise ValueError('Continuous trajectory failed derivative bounds')
        self.ends = np.cumsum(durations)
        self.duration = float(self.ends[-1])
        self.summary = dict(mode='continuous_chunk_quintic',
            nominal_duration_s=len(raw)/30, planned_duration_s=self.duration,
            time_ratio=self.duration/(len(raw)/30),
            time_policy='extend_to_preserve_waypoints_and_derivative_limits',
            driver_clipped_waypoints_preserved=True, endpoint_preserved=True,
            endpoint_physical_deg=self.goals[-1].tolist(),
            endpoint_native_clip_deg=(self.goals[-1]-raw[-1]*self.directions).tolist(),
            endpoint_error_deg=[0.]*7, planning_seconds=time.monotonic()-began)
        self.elapsed = 0.
        self.completed = 0

    @staticmethod
    def _coefficients(delta, durations):
        secants = delta / durations[:, None]
        tangent = np.zeros((len(delta) + 1, 7))
        left, right = secants[:-1], secants[1:]
        tangent[1:-1] = np.where(left * right > 0,
                                np.sign(left) * np.minimum(np.abs(left), np.abs(right)), 0.)
        m0 = tangent[:-1] * durations[:, None]
        m1 = tangent[1:] * durations[:, None]
        # Zero acceleration at both ends of each quintic; shared knot velocity.
        # |m0|, |m1| <= |delta| implies monotone Bernstein control points,
        # therefore no overshoot outside consecutive driver-clipped targets.
        return np.stack([m0, 10*delta - 6*m0 - 4*m1,
                         -15*delta + 8*m0 + 7*m1,
                         6*delta - 3*m0 - 3*m1], axis=-1)

    @staticmethod
    def _derivatives(coeff, u):
        m0, c3, c4, c5 = np.moveaxis(coeff, -1, 0)
        v = m0 + u*u*(3*c3 + u*(4*c4 + 5*c5*u))
        a = u*(6*c3 + u*(12*c4 + 20*c5*u))
        return v, a

    @classmethod
    def _extrema(cls, coeff, durations):
        _, c3, c4, c5 = np.moveaxis(coeff, -1, 0)
        # Acceleration has roots 0, 1, and 6*c3/(20*c5).
        root = np.divide(6*c3, 20*c5, out=np.zeros_like(c3), where=c5 != 0)
        candidates_v = (np.zeros_like(c3), np.ones_like(c3), np.clip(root, 0., 1.))
        # Acceleration extrema are the roots of the quadratic jerk.
        aa, bb, cc = 60*c5, 24*c4, 6*c3
        disc = np.sqrt(np.maximum(0., bb*bb - 4*aa*cc))
        eps = 1e-12 * np.maximum(1., np.maximum(np.abs(bb), np.abs(cc)))
        quadratic = np.abs(aa) > eps
        linear_root = np.divide(-cc, bb, out=np.zeros_like(cc), where=np.abs(bb) > eps)
        roots = [np.where(quadratic, np.divide(-bb + sign*disc, 2*aa,
                 out=np.zeros_like(cc), where=quadratic), linear_root) for sign in (-1, 1)]
        candidates_a = (np.zeros_like(c3), np.ones_like(c3), *(np.clip(x, 0., 1.) for x in roots))
        vmax = np.maximum.reduce([np.abs(cls._derivatives(coeff, u)[0]) for u in candidates_v])
        amax = np.maximum.reduce([np.abs(cls._derivatives(coeff, u)[1]) for u in candidates_a])
        return vmax / durations[:, None], amax / durations[:, None]**2

    def sample(self, elapsed):
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid trajectory time')
        elapsed = min(float(elapsed), self.duration)
        index = min(int(np.searchsorted(self.ends, elapsed, side='left')), len(self.goals)-1)
        start = float(self.ends[index-1]) if index else 0.
        u = np.clip((elapsed-start)/self.durations[index], 0., 1.)
        m0, c3, c4, c5 = self.coeff[index].T
        position = self.knots[index] + u*(m0 + u*u*(c3 + u*(c4 + u*c5)))
        v, a = self._derivatives(self.coeff[index], u)
        v, a = v/self.durations[index], a/self.durations[index]**2
        if elapsed == self.duration:
            position = self.goals[-1].copy(); v = np.zeros(7); a = np.zeros(7)
        return position, v, a, index, float(u)

    def step(self, dt):
        if not np.isfinite(dt) or not 0 < dt <= .15:
            raise ValueError('Invalid control interval')
        self.elapsed = min(self.duration, self.elapsed + dt)
        if self.duration-self.elapsed < 1e-12: self.elapsed = self.duration
        self.position, v, a, index, fraction = self.sample(self.elapsed)
        completed = int(np.searchsorted(self.ends, self.elapsed, side='right'))
        crossed = list(range(self.completed, completed))
        self.completed = completed
        return self.position / self.directions, dict(
            waypoint_complete=bool(crossed), completed_waypoint_indices=crossed,
            completed_waypoints_total=completed, curve_segment_index=index,
            chunk_complete=completed == len(self.goals), segment_fraction=fraction,
            segment_duration_s=float(self.durations[index]), chunk_duration_s=self.duration,
            chunk_elapsed_s=self.elapsed, target_velocity_deg_s=v.tolist(),
            target_acceleration_deg_s2=a.tolist(), model_target_clipped=self.clipped[index].tolist())
