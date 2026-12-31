"""Bind a managed B601 to a registered arm; identity queries never move it."""
import hashlib
import logging
import json
import math
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import time

from collections import deque
from contextlib import ExitStack


class IdentityMismatchError(RuntimeError):
    """A non-retriable mismatch with bounded raw evidence for offline review."""
    def __init__(self,message,evidence):
        super().__init__(message)
        self.evidence=evidence

from .access import PROJECT_ROOT
from .joints import JOINTS


def project_path(root, base, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise RuntimeError('Registration requires a project-relative path')
    path = (base / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError('Registration path escapes the project')
    return path


def registration(role, root=PROJECT_ROOT):
    if role not in ('follower', 'leader'):
        raise RuntimeError('Unknown Rebot role')
    source = root / 'configs/hardware/dual_rebot_identity.json'
    profile = json.loads(source.read_text(encoding='utf-8'))
    if (profile.get('schema') != 'evo-rlt.dual-rebot-identity.v1'
            or set(profile.get('roles', {})) != {'follower', 'leader'}):
        raise RuntimeError('Invalid Rebot identity inventory')
    ports, paths, uids = set(), set(), set()
    for arm in profile['roles'].values():
        port, path = arm.get('interface'), arm.get('usb_path')
        if (not isinstance(port, str) or not re.fullmatch(r'can[0-9]+', port)
                or port in ports or not isinstance(path, str)
                or not path.startswith('pci-') or path in paths
                or arm.get('host_id') != 253 or arm.get('bitrate') != 1000000):
            raise RuntimeError('Invalid/duplicate Rebot CAN binding')
        ports.add(port); paths.add(path)
        identities = arm.get('motor_identities', {})
        if set(identities) != {str(i) for i in range(1, 8)}:
            raise RuntimeError('Expected exactly seven registered motor IDs')
        for uid in identities.values():
            if (not isinstance(uid, str) or not re.fullmatch(r'[0-9a-f]{16}', uid)
                    or uid in ('0'*16, 'f'*16) or uid in uids):
                raise RuntimeError('Missing/invalid/duplicate Rebot motor identity')
            uids.add(uid)
    arm = profile['roles'][role]
    survey_path = project_path(root, source.parent, arm['calibration_survey'])
    survey = json.loads(survey_path.read_text(encoding='utf-8'))
    if survey.get('role') != role:
        raise RuntimeError('Calibration survey role mismatch')
    record = survey.get('existing_calibration')
    if not record:
        raise RuntimeError(f'{role}: no registered independent calibration file')
    calibration = project_path(root, survey_path.parent, record['path'])
    data = calibration.read_bytes()
    if hashlib.sha256(data).hexdigest() != record['sha256']:
        raise RuntimeError('Registered calibration checksum changed')
    values = json.loads(data)
    if set(values) != set(JOINTS) or any(values[j].get('id') != i for i,j in enumerate(JOINTS, 1)):
        raise RuntimeError('Calibration must describe RS motor IDs 1 through 7')
    return dict(arm, role=role, calibration=calibration,
                calibration_sha256=record['sha256'], robot_id=calibration.stem)


def link_snapshot(arm):
    port = arm['interface']
    rows = json.loads(subprocess.check_output(
        ['ip', '-j', '-details', 'link', 'show', 'dev', port], text=True, timeout=3))
    if len(rows) != 1:
        raise RuntimeError(f'{port}: missing CAN interface')
    row = rows[0]
    info = row.get('linkinfo', {}).get('info_data', {})
    if ('UP' not in row.get('flags', []) or info.get('bittiming', {}).get('bitrate') != arm['bitrate']
            or info.get('state') != 'ERROR-ACTIVE'):
        raise RuntimeError(f'{port}: CAN must be UP, ERROR-ACTIVE at the registered bitrate')
    props = subprocess.check_output(['udevadm', 'info', '--query=property',
        '--path=/sys/class/net/'+port], text=True, timeout=3)
    if 'ID_PATH='+arm['usb_path']+'\n' not in props:
        raise RuntimeError(f'{port}: USB path differs from the registered arm')
    return row['ifindex']


IDENTITY_ATTEMPTS = 3
IDENTITY_REPLY_SECONDS = .20
IDENTITY_DEADLINE_SECONDS = 12.


def identity_rounds(interface, *, expected=None, event=None, cancelled=None, quiet=False):
    """Two query rounds per motor, retrying ONLY missing replies, never a mismatch.

    With quiet=False only type-0 reads are sent. Managed verification also pauses
    reports while disabled and restores them afterwards. A successful round observes
    the full receive window to detect conflicting IDs. No response from an old
    queue or a different motor counts toward the current round.
    """
    found = {str(i): [[], []] for i in range(1, 8)}
    if expected is not None and set(expected) != set(found):
        raise ValueError('Expected identities for all seven motors')
    emit = event if event is not None else lambda *a, **k: None
    deadline = time.monotonic() + IDENTITY_DEADLINE_SECONDS

    recent=deque(maxlen=64)

    def check():
        if cancelled is not None and cancelled():
            raise RuntimeError('Identity check cancelled before motor connection')
        if time.monotonic() >= deadline:
            raise RuntimeError('Identity check deadline exceeded before motor connection')

    def receive(bus, cycle, attempt):
        packet, _, flags, _ = bus.recvmsg(16)

        recent.append(dict(monotonic=time.monotonic(),packet_hex=packet.hex(),
                           rx_flags=flags,round=cycle+1,attempt=attempt))
        if flags & (socket.MSG_DONTROUTE | socket.MSG_TRUNC) or len(packet) != 16:
            return None
        aid, dlc, payload = struct.unpack('=IB3x8s', packet)

        if aid & 0x20000000:
            raise RuntimeError('CAN error frame during identity verification')
        if not aid & 0x80000000 or aid & 0x60000000 or dlc != 8:
            return None
        aid &= 0x1fffffff
        mid = str((aid >> 8) & 255)
        if aid >> 24 != 0 or mid not in found:
            return None
        # RobStride type-0 replies use [motor CAN ID:16][0xFE:8].
        # 0xFD is our host address for status traffic, not a UID destination.
        # Match the whole reply header, including its reserved high byte;
        # never classify a payload by whether its bytes resemble a UID/status.
        if aid != (int(mid) << 8 | 0xFE):
            emit('identity_frame_ignored', interface=interface, motor_id=int(mid),
                 round=cycle + 1, attempt=attempt, can_id=f'0x{aid:08x}',
                 observed_payload=payload.hex(), rx_flags=flags,
                 reason='not_a_type0_uid_reply_header')
            return None
        uid = payload.hex()
        # Inspect valid replies even while draining or awaiting another motor.
        # A wrong identity must never be discarded and retried until it matches.
        if expected is not None and uid != expected[mid]:
            emit('identity_mismatch', interface=interface, motor_id=int(mid),
                 round=cycle + 1, attempt=attempt, expected_uid=expected[mid], observed_uid=uid,
                 can_id=f'0x{aid:08x}', dlc=dlc, rx_flags=flags)
            raise IdentityMismatchError(f'{interface}/{mid}: live motor identity mismatch; '
                               f'expected={expected[mid]}, observed={uid}; '
                               f'can_id=0x{aid:08x}, rx_flags={flags}; no retry',
                               dict(interface=interface,motor_id=int(mid),expected_uid=expected[mid],
                                    observed_uid=uid,can_id=f'0x{aid:08x}',rx_flags=flags,
                                    recent_frames=list(recent)))
        return mid, uid

    check()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus, ExitStack() as stack:
        bus.bind((interface,))
        bus.setblocking(False)
        if quiet:
            from .identity_quiet import paused_reports
            def receive_checked():
                receive(bus, -1, 0)
                row = recent[-1]
                packet = bytes.fromhex(row['packet_hex'])
                if len(packet) != 16 or row['rx_flags'] & (socket.MSG_DONTROUTE | socket.MSG_TRUNC):
                    return False
                aid, dlc, _ = struct.unpack('=IB3x8s', packet)
                return bool(aid & 0x80000000 and not aid & 0x60000000 and dlc == 8
                            and (aid >> 24) & 31 in (2, 24))
            stack.enter_context(paused_reports(interface, bus, receive_checked,
                                               check=check, emit=emit))
        for cycle in range(2):
            for mid in range(1, 8):
                for attempt in range(1, IDENTITY_ATTEMPTS + 1):
                    check()
                    end = time.monotonic() + .02
                    while time.monotonic() < end and select.select([bus], [], [], 0)[0]:
                        check()
                        receive(bus, cycle, attempt)  # Validate but do not reuse queued evidence.
                    check()
                    if bus.send(struct.pack('=IB3x8s', 0x80000000 | (0xFD << 8) | mid, 8, bytes(8))) != 16:
                        raise RuntimeError('Incomplete CAN identity read request')
                    end = min(time.monotonic() + IDENTITY_REPLY_SECONDS, deadline)
                    replies = []
                    while time.monotonic() < end:
                        check()
                        if not select.select([bus], [], [], max(0, end-time.monotonic()))[0]:
                            continue
                        reply = receive(bus, cycle, attempt)
                        if reply is not None and reply[0] == str(mid):
                            replies.append(reply[1])
                    emit('identity_query_result', interface=interface, motor_id=mid,
                         round=cycle + 1, attempt=attempt, replies=replies,
                         expected_uid=expected[str(mid)] if expected is not None else None,
                         status='received' if replies else 'missing',
                         retry_pending=not replies and attempt < IDENTITY_ATTEMPTS)
                    if replies:
                        found[str(mid)][cycle] = replies
                        break
        check()
    return found


def verify_live_identity(arm, *, event=None, cancelled=None):
    emit = event if event is not None else lambda *a, **k: None
    if cancelled is not None and cancelled():
        raise RuntimeError('Identity check cancelled before motor connection')
    before = link_snapshot(arm)
    try:
        actual = identity_rounds(arm['interface'], expected=arm['motor_identities'],
                                 event=event, cancelled=cancelled, quiet=True)
    except Exception as exc:
        emit('identity_check_failed', role=arm['role'], interface=arm['interface'], error=str(exc))
        raise
    for mid, uid in arm['motor_identities'].items():
        if any(set(cycle) != {uid} for cycle in actual[mid]):
            kind = 'mismatch' if any(value != uid for cycle in actual[mid] for value in cycle) else 'missing_reply'
            emit('identity_check_failed', role=arm['role'], interface=arm['interface'],
                 motor_id=int(mid), reason=kind, expected_uid=uid, observed_rounds=actual[mid])
            raise RuntimeError(f'{arm["role"]}/{mid}: live motor identity {kind}; '
                               f'expected={uid}, observed_rounds={actual[mid]}')
    if cancelled is not None and cancelled():
        raise RuntimeError('Identity check cancelled before motor connection')
    if before != link_snapshot(arm):
        raise RuntimeError('CAN interface changed during identity verification')
    return actual


def verify_config(config, role, *, event=None, cancelled=None):
    """Called under the lifecycle lease, before constructing MotorBridge."""
    arm = registration(role)
    if (config.can_adapter != 'socketcan' or config.port != arm['interface']
            or config.id != arm['robot_id'] or config.calibration_dir is None
            or (Path(config.calibration_dir)/f'{config.id}.json').resolve() != arm['calibration']
            or config.joint_limits != joint_limits(arm)
            or any(tuple(config.motor_can_ids[j]) != (i, 253) for i, j in enumerate(JOINTS, 1))):
        raise RuntimeError('Robot configuration differs from its registered arm')
    verify_live_identity(arm, event=event, cancelled=cancelled)
    from .driver_limits import verify_live
    verify_live(config, event=event)
    return arm


def joint_limits(arm):
    """Both roles use the existing follower physical range."""
    from .driver_limits import load
    if arm.get('joint_lower_limits_deg'):
        raise RuntimeError('Per-role joint-limit overrides are no longer permitted')
    return {j:tuple(bounds) for j,bounds in load()['joint_limits_deg'].items()}


def apply_registered_limits(config, role):
    arm = registration(role)
    approved = joint_limits(arm)
    from .home_geometry import B601HomeGeometry
    native = {j:tuple(bounds) for j,bounds in zip(JOINTS,B601HomeGeometry().config['driver_motor_limits_deg'])}
    existing = {name:tuple(bounds) for name,bounds in config.joint_limits.items()}
    if existing != native and existing != approved:
        raise RuntimeError('Robot limits differ from nominal or registered limits')
    config.joint_limits = approved
    from .driver_limits import apply
    apply(config)


def read_only_health(arm):
    """No Controller, enable, torque-off, fault clear, target or zero write."""
    from .disabled_startup import StartupTelemetry, validate_disabled
    limits = joint_limits(arm)
    # Type-2 position spans 8*pi over 65535 steps. Exact zero lies halfway
    # between codes 32767 and 32768, i.e. about +/-0.0109865 degrees. Account
    # only for that half-step in this status-based admission comparison;
    # keep physical driver limits, hold targets and home planning unchanged.
    half_step_deg = 720. / 65535.
    identities = verify_live_identity(arm)
    probe = StartupTelemetry(arm['interface'])
    samples, problems = [], []
    try:
        for _ in range(3):
            rows = probe.sample()
            samples.append(rows)
            try:
                validate_disabled(rows, allow_latched=True)
            except RuntimeError as exc:
                problems.append(str(exc))
            for i, name in enumerate(JOINTS, 1):
                bounds = limits[name]
                position = rows[i]['position_deg']
                if not bounds[0]-half_step_deg-1e-9 <= position <= bounds[1]+half_step_deg+1e-9:
                    problems.append(f'{name}={position:.3f}deg outside [{bounds[0]:.3f}, {bounds[1]:.3f}]deg')
            if any(abs(rows[i]['position_deg']-samples[0][i]['position_deg']) > .5 for i in rows):
                problems.append('Arm moved during disabled observation')
    finally:
        probe.close()
    return {'role':arm['role'], 'interface':arm['interface'], 'identity_rounds':identities,
            'samples':samples, 'blockers':list(dict.fromkeys(problems)),
            'joint_limits_deg':limits, 'status_position_half_step_deg':half_step_deg,
            'motor_enable_or_motion_sent':False, 'calibration_sha256':arm['calibration_sha256']}
