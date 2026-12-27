"""Pure control/measurement helpers for supervised leader commissioning.

No hardware imports. Gravity identification is local, bidirectional and valid
only inside the bounded experiment; it never commissions a production profile.
"""
import json
import math
from pathlib import Path
import uuid

import numpy as np

from .lifecycle import CommandRejected,ThermalReturnRequired
from .position_probe import KP, KD
from .thermal_policy import START_UPPER_EXCLUSIVE_C,AUTO_HOME_C,DRIVER_DISABLE_C

COMPLIANT_KP = np.full(6, 15.)
COMPLIANT_KD = np.full(6, 2.5)
CALIBRATION_SECONDS = 90.
START_MAX_TEMPERATURE_C = START_UPPER_EXCLUSIVE_C
THERMAL_PRETRIP_C = AUTO_HOME_C


def check_start_temperature(reports):
    """Do not enable an already hot arm for a prolonged loaded experiment."""
    for role,report in reports.items():
        values=[float(x['temperature_c']) for x in report['samples'][-1].values()]
        if not values or not np.isfinite(values).all() or max(values)>=START_MAX_TEMPERATURE_C:
            raise CommandRejected(f'{role}: cool all motors below {START_MAX_TEMPERATURE_C:g} C before enabling')


def check_start_temperature_value(temperature):
    if not math.isfinite(float(temperature)) or float(temperature)>=START_MAX_TEMPERATURE_C:
        raise CommandRejected(f'Cool all motors below {START_MAX_TEMPERATURE_C:g} C before enabling supported guidance')


def thermal_pretrip(temperature, phase):
    if not math.isfinite(temperature):
        raise CommandRejected('Invalid manual temperature')
    if temperature>=DRIVER_DISABLE_C:
        from .feedback import MotorFeedbackError
        raise MotorFeedbackError(f'Driver disable temperature reached: {temperature:g} C')
    if temperature>=THERMAL_PRETRIP_C and phase not in ('fault_hold','return_hold'):
        raise ThermalReturnRequired(f'Thermal automatic return at {temperature:g} C (threshold {THERMAL_PRETRIP_C:g} C)')


def smooth(x):
    x = float(np.clip(x, 0., 1.))
    return x*x*(3.-2.*x)


class EncoderVelocity:
    def __init__(self):
        self.previous = None
        self.filtered = np.zeros(7)
        self.raw = np.zeros(7)

    def update(self, t, q):
        q = np.asarray(q, dtype=float)
        if self.previous is None:
            raw = np.zeros(7)
        else:
            old_t, old_q = self.previous
            dt = min(max(t-old_t, 1e-4), .5)
            raw = (q-old_q)/dt
            self.filtered += dt/(.03+dt)*(raw-self.filtered)
        self.previous = (t, q.copy())
        self.raw = raw.copy()
        return raw, self.filtered.copy()


class VelocityLock:
    """Measured-target FOLLOW and fixed-target LOCKED with hysteresis.

    Uses joint encoder speed (not the SDK's unreliable mechVel). Unlike the
    upstream EE-Jacobian example, thresholds here are explicitly in deg/s.
    It is not a human-force detector; an independent speed guard is required.
    """
    def __init__(self, q):
        self.target = np.asarray(q, dtype=float).copy()
        self.state = 'LOCKED'
        self.quiet_since = None
        self.quiet_origin = None
        self.moving_since = None
        self.motion_origin = self.target.copy()
        self.armed = False

    def update(self, t, q, velocity, *, allow_follow):
        q = np.asarray(q, dtype=float)
        speed = float(np.max(np.abs(velocity[:6])))
        if allow_follow and not self.armed:
            # Subtract the settled elastic/gravity bias rather than treating
            # existing target error as a new touch when the operator arms it.
            self.motion_origin = q.copy()
        self.armed = allow_follow
        if self.state == 'LOCKED':
            delta = q[:6]-self.motion_origin[:6]
            directed = delta*np.asarray(velocity[:6])
            slow_displacement = np.any((np.abs(delta)>=.5) & (directed>.1))
            moving = allow_follow and (speed > 1.5 or slow_displacement)
            self.moving_since = (t if self.moving_since is None else self.moving_since) if moving else None
            if self.moving_since is not None and t-self.moving_since >= .06:
                self.state = 'FOLLOW'
                self.quiet_since = None
                self.quiet_origin = None
        if self.state == 'FOLLOW':
            self.target = q.copy()
            quiet = speed < .6
            if not quiet:
                self.quiet_since = None
                self.quiet_origin = None
            elif self.quiet_origin is None or np.max(np.abs(q[:6]-self.quiet_origin[:6]))>.05:
                # Slow intentional movement is not a release just because it
                # stays below the speed threshold. Encoder quantization is
                # ~0.022deg, below this measured-displacement allowance.
                self.quiet_since = t
                self.quiet_origin = q.copy()
            if self.quiet_since is not None and t-self.quiet_since >= .2:
                self.state = 'LOCKED'
                self.moving_since = None
                self.motion_origin = q.copy()
        return self.target.copy()


class HandGuideDamping:
    """Dissipative soft speed restraint before the independent hard guard.

    Only native motor Kd changes: no host velocity feedforward, positive torque
    assistance, hard-limit relaxation or motion-direction latch is introduced.
    """
    def __init__(self, *, floor=None, begin_deg_s=8., full_deg_s=18.):
        self.floor=np.asarray(COMPLIANT_KD if floor is None else floor,dtype=float).copy()
        try:
            schedules=[]
            for value in (begin_deg_s,full_deg_s):
                schedule=np.asarray(value,dtype=float)
                if schedule.ndim==0:schedule=np.full(6,float(schedule))
                schedules.append(schedule.copy())
            self.begin,self.full=schedules
        except (TypeError,ValueError) as exc:
            raise CommandRejected('Invalid hand-guidance damping profile') from exc
        if (self.floor.shape!=(6,) or not np.isfinite(self.floor).all()
                or np.any(self.floor<COMPLIANT_KD) or np.any(self.floor>np.asarray(KD))
                or self.begin.shape!=(6,) or self.full.shape!=(6,)
                or not np.isfinite(self.begin).all() or not np.isfinite(self.full).all()
                or np.any(self.begin<0.) or np.any(self.begin>=self.full)
                or np.any(self.full>360.)):
            raise CommandRejected('Invalid hand-guidance damping profile')
        self.kd=self.floor.copy()
        self.previous=None

    def update(self,t,velocity):
        velocity=np.asarray(velocity,dtype=float)
        if velocity.shape!=(7,) or not np.isfinite(velocity).all():
            raise CommandRejected('Invalid speed for hand-guidance damping')
        if self.previous is None:
            self.previous=t
            return self.kd.copy()
        dt=min(max(t-self.previous, 1e-4), .5)
        self.previous=t
        x=np.clip((np.abs(velocity[:6])-self.begin)/(self.full-self.begin),0.,1.)
        blend=x*x*(3.-2.*x)
        ceiling=np.asarray(KD)
        desired=self.floor+blend*(ceiling-self.floor)
        # At most 120 ms for a full rise; slower release avoids a sudden
        # reduction of resistance when the operator reverses or stops.
        up=(ceiling-self.floor)*dt/.12
        down=(ceiling-self.floor)*dt/.4
        self.kd+=np.clip(desired-self.kd,-down,up)
        return self.kd.copy()


class CaptureHold:
    """Continuous static torque, increased damping, then native position hold.

    Captures the last commanded spring+feedforward torque at fresh measured q.
    It does not send a home target. A later explicit home command is separate.
    """
    def __init__(self, t, q, target, ff, kp, kd):
        self.t = t
        self.q = np.asarray(q, dtype=float).copy()
        self.ff = np.asarray(ff, dtype=float).copy()
        self.kp = np.asarray(kp, dtype=float).copy()
        self.kd = np.asarray(kd, dtype=float).copy()
        self.torque = self.kp*np.deg2rad(np.asarray(target)[:6]-self.q[:6])+self.ff

    def frame(self, t):
        a = smooth((t-self.t)/.4)
        b = smooth((t-self.t)/.5)
        kp = (1-a)*self.kp+a*np.asarray(KP)
        kd = (1-b)*self.kd+b*np.asarray(KD)
        ff = (1-a)*self.ff
        target = self.q.copy()
        target[:6] += np.rad2deg((self.torque-ff)/kp)
        return target, ff, kp, kd


def calibration_target(t, reference):
    if not math.isfinite(t) or not 0 <= t <= CALIBRATION_SECONDS:
        raise CommandRejected('Invalid bidirectional calibration time')
    q = np.asarray(reference, dtype=float).copy()
    axis = min(int(t//30), 2)+1
    u = min(t-(axis-1)*30, 30.)
    for start, end, a, b in ((0,5,0,-3), (5,15,-3,3), (15,25,3,-3), (25,30,-3,0)):
        if u <= end:
            q[axis] += a+(b-a)*smooth((u-start)/(end-start))
            # Only the complete up/down legs qualify for friction separation.
            direction = 1 if 5.5 < u < 14.5 else -1 if 15.5 < u < 24.5 else 0
            return q, axis, direction


def check_manual_excursion(q, origin, radius):
    if origin is None:
        raise CommandRejected('No measured manual origin')
    if np.any(np.abs(np.asarray(q)[:6]-np.asarray(origin)[:6])>np.asarray(radius)):
        raise CommandRejected('Local calibrated manual envelope exceeded')


def identify_gravity(rows, *, deflection_yield_nm=None):
    """Pair opposite motions at the same measured angle, not static stiction."""
    scales = np.array([1., .98, .98, 1., 1., 1.])
    if deflection_yield_nm is not None:
        deflection_yield_nm=np.asarray(deflection_yield_nm,dtype=float)
        if (deflection_yield_nm.shape!=(6,) or not np.isfinite(deflection_yield_nm).all()
                or np.any(deflection_yield_nm<=0)):
            raise CommandRejected('Invalid deflection calibration force bands')
    evidence = {}
    for axis in (1, 2, 3):
        samples = [r for r in rows if r['axis'] == axis and r['direction']
                   and .25 <= r['direction']*r['velocity'][axis] <= 3.]
        groups = {d: [r for r in samples if r['direction'] == d] for d in (1,-1)}
        if any(len(g)<25 or np.ptp([r['q'][axis] for r in g])<4. for g in groups.values()):
            raise CommandRejected(f'Axis {axis+1}: insufficient actual bidirectional motion')
        pairs = []
        low = max(min(r['q'][axis] for r in g) for g in groups.values())
        high = min(max(r['q'][axis] for r in g) for g in groups.values())
        for center in np.arange(math.ceil(low*2)/2, high, .5):
            sides = [[r for r in groups[d] if abs(r['q'][axis]-center)<.25] for d in (1,-1)]
            if any(len(s)<3 for s in sides):
                continue
            if deflection_yield_nm is not None:
                poses=[np.median([r['q'] for r in s],axis=0) for s in sides]
                if np.max(np.abs(poses[0]-poses[1]))>.5:continue
            torques = []
            model = []
            reported_errors=[]
            for side in sides:
                estimates = [KP[axis]*math.radians(r['target'][axis]-r['q'][axis])
                             -KD[axis]*math.radians(r['velocity'][axis]) for r in side]
                reported = [r['torques'][axis] for r in side]
                reported_errors.append(float(abs(np.median(estimates)-np.median(reported))))
                if abs(np.median(estimates)-np.median(reported))>.6:
                    raise CommandRejected(f'Axis {axis+1}: PD/reported torque mismatch')
                torques.append(float(np.median(estimates)))
                model.append(float(np.median([r['model'][axis] for r in side])))
            if min(model)<.05:
                raise CommandRejected('Insufficient loaded gravity signal')
            pair=dict(angle_deg=float(center), scale=sum(torques)/sum(model),
                      friction_nm=(torques[0]-torques[1])/2)
            if deflection_yield_nm is not None:
                pair.update(pd_gravity_nm=sum(torques)/2,model_gravity_nm=sum(model)/2,
                            reported_pd_error_nm=max(reported_errors))
            pairs.append(pair)
        if len(pairs)<5:
            raise CommandRejected(f'Axis {axis+1}: insufficient matched-angle bins')
        scale = float(np.median([p['scale'] for p in pairs]))
        spread = float(np.ptp([p['scale'] for p in pairs]))
        friction = float(np.median([p['friction_nm'] for p in pairs]))
        if not .7<=scale<=1.25 or (deflection_yield_nm is None and spread>.15) or not -.1<=friction<=2.:
            raise CommandRejected(f'Axis {axis+1}: inconsistent local gravity/friction estimate: '
                                  f'scale={scale}, spread={spread}, friction={friction}')
        fitted_scale = scale
        if deflection_yield_nm is not None and axis == 1:
            # A near-entry shoulder ratio is not a mass calibration: the
            # shoulder gravity changes sign across measured postures. Applying
            # the local ~0.81 ratio globally increased the bent-pose residual.
            # Keep the native model and admit its ACTUAL residual below. Do not
            # silently choose the local ratio again when that budget fails.
            scale = 1.
        scales[axis] = scale
        evidence[str(axis+1)] = dict(scale=scale, scale_range=spread,
                                     friction_nm=friction, matched_bins=pairs)
        if deflection_yield_nm is not None:
            # A local, conservative force budget for the position-supported
            # controller. Include measured model residual, friction, motor/PD
            # discrepancy and one encoder step. Keep 25% of the yielding band
            # unused. This is not a statistical confidence bound or a global
            # gravity validation, and never changes the legacy ratio gate.
            terms=dict(model_residual=max(abs(p['pd_gravity_nm']-scale*p['model_gravity_nm']) for p in pairs),
                friction=max(abs(p['friction_nm']) for p in pairs),
                reported_pd=max(p['reported_pd_error_nm'] for p in pairs),
                encoder_step=float(KP[axis]*math.radians(.022)))
            budget=sum(terms.values());limit=.75*deflection_yield_nm[axis]
            if budget>limit:
                raise CommandRejected(f'Axis {axis+1}: support uncertainty consumes yielding margin: '
                                      f'budget={budget}, limit={limit}, terms={terms}')
            evidence[str(axis+1)].update(method='deflection_force_budget',force_budget_nm=budget,
                force_budget_limit_nm=float(limit),force_budget_terms_nm=terms,
                fitted_local_scale=fitted_scale,
                scale_policy='native_shoulder_model' if axis == 1 else 'local_ratio',
                validity='sampled local poses only; not a touch detector or full-workspace bound')
    return scales, evidence


class OperatorMailbox:
    """A phase-bound acknowledgement; waiting never blocks the control loop."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.token = uuid.uuid4().hex
        self.phase = None

    def status(self, phase, **fields):
        if phase != self.phase:
            self.phase = phase
            self.token = uuid.uuid4().hex
        value = dict(phase=phase, token=self.token, **fields)
        temporary = self.directory/'status.tmp'
        temporary.write_text(json.dumps(value, indent=2)+'\n')
        temporary.replace(self.directory/'status.json')

    def poll(self, allowed):
        path = self.directory/'operator.json'
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        path.unlink(missing_ok=True)
        if data.get('token') != self.token or data.get('action') not in allowed:
            return None
        return data['action']


def operator_command(directory, action):
    directory = Path(directory)
    status = json.loads((directory/'status.json').read_text())
    if action not in status['allowed_actions']:
        raise ValueError('Action is not admitted in the current phase')
    temporary = directory/'operator.tmp'
    temporary.write_text(json.dumps(dict(token=status['token'], action=action))+'\n')
    temporary.replace(directory/'operator.json')
    return dict(action=action, phase=status['phase'])


def reuse_local_calibration(source, before, reference, *, runs_root, now):
    """Recompute a hardware-bound, previously accepted on-machine local experiment.

    This is an explicit repeat-test input, never a production calibration. A
    failed fit or changed hardware/zero/model is not admitted. Pose and elapsed
    age do not invalidate it. The next run still checks current holding load.
    """
    source = Path(source).resolve()
    if source.parent != Path(runs_root).resolve():
        raise CommandRejected('Calibration source must be a project manual run')
    summary = json.loads((source/'summary.json').read_text())
    old = json.loads((source/'preflight.json').read_text())
    from .deflection_calibration import binding_matches,contract
    if not binding_matches(summary['plan'].get('calibration_contract'),contract()):
        raise CommandRejected('Local calibration hardware/model provenance changed or is untraceable')
    for key in ('calibration_sha256','identity_rounds'):
        if old['leader'][key] != before['leader'][key]:
            raise CommandRejected('Local calibration device/encoder binding changed')
    effects = summary['effects']
    records = [json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()]
    fault=effects.get('fault')
    admitted_fault=fault in (None,'CommandRejected: Local calibrated manual envelope exceeded')
    observation=source/'operator_speed_observation.json'
    if (isinstance(fault,str) and fault.startswith('CommandRejected: Hand-guidance speed guard:')
            and observation.exists()):
        user=json.loads(observation.read_text())
        trips=[r for r in records if r['event']=='manual_fault_latched' and r.get('reason')==fault]
        # This admits only reuse of the earlier calibration, not approval of
        # the failed hand-guidance test or relaxation of its speed protection.
        admitted_fault=(len(trips)==1 and user.get('schema')=='evo-rlt.operator-speed-observation.v1'
            and user.get('answer')=='continuous_hand_push' and user.get('source_run')==source.name
            and user.get('fault_event_time')==trips[0]['time'])
    entry=[r for r in records if r['event']=='manual_sample' and r.get('phase')=='entry_hold']
    entry_ok=False
    if len(entry)>=30:
        times=np.array([r['elapsed_s'] for r in entry])
        q=np.array([r['physical_deg'][:6] for r in entry])
        entry_ok=(times[-1]-times[0]>=7.8 and np.all(np.diff(times)>0) and np.max(np.diff(times))<=.15
            and np.max(np.abs(q-q[0]))<=5. and all(r['lock_state']=='LOCKED' for r in entry[10:]))
    if (not summary['final_all_disabled'] or not effects.get('capture_verified')
            or not entry_ok or not admitted_fault or summary.get('error') is not None
            or any(r['event']=='motor_feedback_fault' for r in records)):
        raise CommandRejected('Source run did not qualify local gravity and initial hold')
    fits = [r for r in records if r['event']=='paired_gravity_identified']
    if len(fits)!=1 or not np.isfinite([now,fits[0]['time']]).all() or fits[0]['time']>now:
        raise CommandRejected('Local gravity evidence missing or timestamp invalid/future')
    scale, evidence = identify_gravity([r for r in records if r['event']=='bidirectional_sample'])
    if not np.allclose(scale,fits[0]['scale'],rtol=0,atol=1e-10) or evidence!=effects['calibration']:
        raise CommandRejected('Recomputed calibration differs from recorded evidence')
    return scale, evidence
