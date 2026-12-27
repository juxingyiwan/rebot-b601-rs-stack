"""Offline, evidence-bound gravity calibration. Never opens CAN or approves motion.

Coordinate observations are independent physical measurements, not model output.
PD sweeps use the target active BEFORE feedback collection and measured direction.
Fitted scales are candidates; validation on held-out poses and physical float
stability remain separate from producing a numerically identifiable fit.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .access import PROJECT_ROOT
from .gravity_reference import GravityFrame, six
from .joints import JOINTS
from .registered_arm import registration, project_path

SCHEMA = 'evo-rlt.gravity-calibration-input.v1'


def binding(role, model_path, root=PROJECT_ROOT):
    arm = registration(role, root=Path(root))
    zero = project_path(Path(root), Path(root)/'configs/hardware', arm['zero_reference'])
    return dict(role=role, motor_identities=arm['motor_identities'],
                calibration_sha256=arm['calibration_sha256'],
                zero_reference_sha256=hashlib.sha256(zero.read_bytes()).hexdigest(),
                urdf_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest())


def template(role, model_path, root=PROJECT_ROOT):
    return dict(schema=SCHEMA, **binding(role, model_path, root),
                contact_free_verified=False, away_from_stops_verified=False,
                payload_description='', coordinate_method='',
                coordinate_samples=[], sweeps=[],
                instructions={
                    'coordinate_samples': 'At least 3 independent physical poses: motor_deg[6], model_deg[6]. Each axis needs >=1deg span; <=0.25deg residual.',
                    'sweeps': 'Each item: axis (0..5), rows. Only zero-feedforward PD samples; no support load/contact. >=4 paired pose bins, >=5deg span and >=0.2Nm model excitation per fitted axis.',
                    'rows': 'elapsed_s, feedback_age_s[6], physical_deg[7], pd_target_physical_deg[7] (previously applied target), position_kp[6], position_kd[6], feedforward_nm[6].',
                    'scope': 'No automatic motion or profile installation. Existing micro-probes are diagnostics, not sufficient calibration data.'})


def coordinate_fit(samples):
    if len(samples) < 3:
        raise ValueError('At least three independent physical reference poses are required')
    motor = np.array([six(r['motor_deg']) for r in samples])
    model = np.array([six(r['model_deg']) for r in samples])
    if np.any(np.ptp(motor, axis=0) < 1.) or np.any(np.ptp(model, axis=0) < 1.):
        raise ValueError('Physical direction/reference coverage is insufficient on one or more axes')
    sign = []; offset = []; residual = []
    for axis in range(6):
        candidates = []
        for direction in (1., -1.):
            delta = model[:, axis]-direction*motor[:, axis]
            bias = float(np.median(delta))
            candidates.append((float(np.max(np.abs(delta-bias))), direction, bias))
        error, direction, bias = min(candidates)
        if error > .25:
            raise ValueError(f'Physical coordinate residual exceeds 0.25deg on {JOINTS[axis]}')
        sign.append(direction); offset.append(bias); residual.append(error)
    return GravityFrame(tuple(sign), tuple(offset)), residual


def paired_measurements(rows, axis, gravity):
    """Match opposite directions at similar measured FULL poses; no whole-sweep averaging."""
    from .dual_control import vector
    if type(axis) is not int or not 0 <= axis < 6 or len(rows) < 30:
        raise ValueError('Invalid axis or insufficient PD sweep samples')
    t = np.asarray([r['elapsed_s'] for r in rows], dtype=float)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or np.any(np.diff(t) > .2):
        raise ValueError('PD sweep timestamps are missing, stale or non-monotonic')
    q = np.array([vector(r['physical_deg']) for r in rows])
    target = np.array([vector(r['pd_target_physical_deg']) for r in rows])
    kp = np.array([six(r['position_kp']) for r in rows])
    kd = np.array([six(r['position_kd']) for r in rows])
    age = np.array([six(r['feedback_age_s']) for r in rows])
    ff = np.array([six(r['feedforward_nm']) for r in rows])
    if (np.any(age < 0) or np.any(age > .1) or np.any(ff != 0)
            or np.any(kp <= 0) or np.any(kd <= 0)
            or not np.all(kp == kp[0]) or not np.all(kd == kd[0])):
        raise ValueError('PD calibration requires fresh feedback, unchanged positive gains and zero feedforward')
    v = np.gradient(q, t, axis=0)
    effort = kp*np.deg2rad(target[:, :6]-q[:, :6])-kd*np.deg2rad(v[:, :6])
    up = np.flatnonzero((v[:, axis] > .05) & (v[:, axis] <= 2.))
    down = np.flatnonzero((v[:, axis] < -.05) & (v[:, axis] >= -2.))
    if len(up) < 5 or len(down) < 5 or np.ptp(q[:, axis]) < 5.:
        raise ValueError('Insufficient actual bidirectional motion/excitation; micro-probes cannot calibrate gravity')
    # Independent 1deg pose bins avoid repeated timestamps inflating fit support.
    pairs = []; used = set()
    for i in up:
        key = int(np.floor(q[i, axis]))
        if key in used: continue
        distance = np.max(np.abs(q[down, :6]-q[i, :6]), axis=1)
        j = int(down[np.argmin(distance)])
        if np.min(distance) > .2: continue
        used.add(key)
        prediction = float((six(gravity(q[i]))[axis]+six(gravity(q[j]))[axis])/2)
        pairs.append(dict(position_deg=float(q[i, axis]), model_nm=prediction,
                          paired_pd_nm=float((effort[i, axis]+effort[j, axis])/2),
                          friction_nm=float(abs(effort[i, axis]-effort[j, axis])/2)))
    return pairs


def fit_scale(pairs):
    if len(pairs) < 4:
        raise ValueError('At least four distinct matched pose bins are required')
    x = np.array([r['model_nm'] for r in pairs]); y = np.array([r['paired_pd_nm'] for r in pairs])
    if not np.isfinite([*x, *y]).all() or np.ptp(x) < .2:
        raise ValueError('Gravity scale is unidentifiable at these poses')
    # Every pose is held out once. No additive torque bias to hide a frame/contact error.
    errors = []
    for i in range(len(x)):
        mask = np.arange(len(x)) != i
        denom = float(x[mask]@x[mask])
        if denom < .01: raise ValueError('Insufficient model excitation')
        scale = float(x[mask]@y[mask]/denom)
        errors.append(float(scale*x[i]-y[i]))
    scale = float(x@y/(x@x)); bound = max(.1, .1*float(np.max(np.abs(y))))
    if not .5 <= scale <= 1.2 or max(map(abs, errors)) > bound:
        raise ValueError('Scale or held-out residual invalid; inspect frame, payload, contact and friction')
    return dict(scale=scale, held_out_max_error_nm=max(map(abs, errors)),
                held_out_bound_nm=bound, pose_bins=len(pairs), bias_nm=0.)


def analyze(data, *, expected, gravity_factory):
    report = dict(schema='evo-rlt.gravity-calibration-report.v1', software_analysis_completed=True,
                  candidate_fit_valid=False, gravity_execution_ready=False, commissioned=False,
                  motor_enable_or_motion_sent=False, blockers=[], fitted_axes={})
    try:
        if data.get('schema') != SCHEMA or any(data.get(k) != v for k, v in expected.items()):
            raise ValueError('Calibration dataset identity, encoder zero or URDF differs')
        if (data.get('contact_free_verified') is not True or data.get('away_from_stops_verified') is not True
                or not str(data.get('payload_description') or '').strip()
                or not str(data.get('coordinate_method') or '').strip()):
            raise ValueError('Independent coordinate method, payload and contact/stop clearance evidence required')
        frame, residual = coordinate_fit(data['coordinate_samples'])
        report['candidate_frame'] = dict(sign=list(frame.sign), offset_deg=list(frame.offset_deg),
                                         max_residual_deg=residual, verified=False)
        gravity = gravity_factory(frame)
        groups = {}
        for sweep in data['sweeps']:
            axis = sweep['axis']
            groups.setdefault(axis, []).extend(paired_measurements(sweep['rows'], axis, gravity))
        if not groups: raise ValueError('No valid bidirectional PD sweeps supplied')
        for axis, pairs in groups.items():
            # Separate sweeps at the same pose must not increase independent coverage.
            unique = {int(np.floor(p['position_deg'])): p for p in pairs}
            report['fitted_axes'][JOINTS[axis]] = fit_scale(list(unique.values()))
        report['candidate_fit_valid'] = True
        report['blockers'].append('Candidate only: independent per-joint compensation and hands-off stability acceptance required')
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        report['blockers'].append(str(exc))
    return report


def run(dataset=None, *, role='leader', root=PROJECT_ROOT):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .dual_control import DriverGravity
    root = Path(root).resolve()
    arm = registration(role, root=root)
    config = SeeedB601RSFollowerConfig(port=arm['interface'], cameras={})
    if dataset is None:
        return template(role, config.gravity_urdf_path, root)
    path = Path(dataset); path = (root/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root): raise ValueError('Calibration input must be project-owned')
    blob = path.read_bytes()
    result = analyze(json.loads(blob), expected=binding(role, config.gravity_urdf_path, root),
                     gravity_factory=lambda frame: DriverGravity(SimpleNamespace(config=config, motor_names=JOINTS), frame=frame))
    result.update(input_path=str(path.relative_to(root)), input_sha256=hashlib.sha256(blob).hexdigest())
    return result
