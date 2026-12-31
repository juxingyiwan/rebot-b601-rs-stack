"""Bounded acknowledgement of latched faults BEFORE any motor is enabled.

The old follower cleared errors on disconnect. Managed shutdown intentionally
does not: clearing a running motor fault must never authorize further motion.
This separate startup phase acknowledges only the observed supply/driver latch
combination, after fresh evidence that the complete arm is already disabled.
No enable, target, mode change, zero-register write or retry is available here.
"""
import math
import struct
import threading
import time

from .feedback import MotorFeedbackError, TEMPERATURE_LIMIT_C
from .joints import JOINTS


class StartupTelemetry:
    """Fixed read/report requests and one explicit fault acknowledgement."""
    def __init__(self, channel='can0'):
        import can
        self.can = can
        self.bus = can.Bus(channel=channel, interface='socketcan', receive_own_messages=False,
            can_filters=[dict(can_id=(kind<<24)|0xFD,can_mask=0x1F0000FF,extended=True)
                         for kind in (2,17,21)])
        self.cleared = set()
        self.fault_reports = {}

    def _send(self, kind, mid, data):
        self.bus.send(self.can.Message(arbitration_id=(kind << 24) | (0xFD << 8) | mid,
                                      is_extended_id=True, data=data), timeout=.05)

    def sample(self):
        # Do not send fresh read requests into a socket filled by an idle
        # interval. Old replies cannot satisfy this sample; an unbounded flood
        # must fail before any more requests are sent. Never hide CAN errors.
        drain_deadline=time.monotonic()+.02
        for _ in range(4096):
            old=self.bus.recv(timeout=0)
            if old is None:break
            if old.is_error_frame:
                raise MotorFeedbackError('CAN error in queued disabled-startup feedback')
            if time.monotonic()>=drain_deadline:
                raise MotorFeedbackError('Disabled-startup receive queue did not drain')
        else:
            raise MotorFeedbackError('Disabled-startup receive queue exceeded bound')
        started = time.time()
        deadline = time.monotonic() + .30
        samples = {i: {} for i in range(1, 8)}
        for mid in samples:
            self._send(17, mid, bytes.fromhex('1c70000000000000'))  # VBUS read only
            self._send(24, mid, bytes([1, 2, 3, 4, 5, 6, 1, 0]))
            time.sleep(.001)
        while time.monotonic() < deadline:
            msg = self.bus.recv(timeout=.002)
            if msg is None:
                continue
            if msg.is_error_frame:
                raise MotorFeedbackError('CAN error during disabled startup')
            mid = (msg.arbitration_id >> 8) & 255
            kind = (msg.arbitration_id >> 24) & 31
            if not (msg.is_rx and msg.is_extended_id and not msg.is_remote_frame
                    and msg.arbitration_id & 255 == 0xFD and mid in samples
                    and msg.dlc == 8 and len(msg.data) == 8
                    and started <= msg.timestamp <= time.time() + .02):
                continue
            data = bytes(msg.data)
            row = samples[mid]
            if kind == 2 and not data.startswith(bytes.fromhex('00c456')):
                vmax = 50. if mid <= 3 else 33.
                row.update(timestamp=msg.timestamp, flags=row.get('flags', 0) | ((msg.arbitration_id >> 16) & 63),
                           mode=row.get('mode', 0) | ((msg.arbitration_id >> 22) & 3),
                           position_deg=(int.from_bytes(data[:2], 'big') / 65535 * 8 * math.pi - 4 * math.pi) * 180 / math.pi,
                           velocity=(int.from_bytes(data[2:4], 'big') / 65535 * 2 - 1) * vmax,
                           temperature_c=int.from_bytes(data[6:8], 'big', signed=True) / 10)
            elif kind == 17 and int.from_bytes(data[:2], 'little') == 0x701C:
                if (msg.arbitration_id >> 16) & 255:
                    raise MotorFeedbackError(f'Motor {mid}: VBUS read failed')
                row.update(vbus=struct.unpack('<f', data[4:])[0], vbus_timestamp=msg.timestamp)
            elif kind == 21:
                row.update(fault=row.get('fault', 0) | int.from_bytes(data[:4], 'little'),
                           warning=row.get('warning', 0) | int.from_bytes(data[4:], 'little'))
                self.fault_reports[mid] = (msg.timestamp, row['fault'], row['warning'])
                if row['fault'] & ~6 or row['warning']:
                    raise MotorFeedbackError(f'Motor {mid}: non-recoverable detailed startup fault')
            # Wait for detailed reports when status reports a fault. Healthy
            # motors need not emit type 21. Drain briefly to catch late faults.
            if all('flags' in r and 'vbus' in r and (not r['flags'] or 'fault' in r
                   or (i in self.fault_reports and time.time()-self.fault_reports[i][0] <= .5))
                   for i, r in samples.items()):
                deadline = min(deadline, time.monotonic() + .005)
        now = time.time()
        for mid, row in samples.items():
            if ('flags' not in row or 'vbus' not in row
                    or max(now-row['timestamp'], now-row['vbus_timestamp']) > .50):
                raise MotorFeedbackError(f'Motor {mid}: missing fresh disabled-startup feedback')
            # Type 21 is rate-limited by firmware; it is not an ACK to every
            # type-24 request. Keep a bounded report only while matching the
            # fresh status flags. The target cache is invalidated before clear.
            if row['flags'] and 'fault' not in row and mid in self.fault_reports:
                timestamp, fault, warning = self.fault_reports[mid]
                if 0 <= now-timestamp <= .5:
                    row.update(fault=fault, warning=warning)
        return samples

    def acknowledge(self, mid):
        if mid not in range(1, 8) or mid in self.cleared:
            raise MotorFeedbackError('Repeated/invalid startup fault acknowledgement')
        self.cleared.add(mid)  # a failed send must not be retried
        self.fault_reports.pop(mid, None)
        # RobStride type 4, byte 0 = 1. This is torque-off + clear, NEVER enable.
        self._send(4, mid, bytes([1, 0, 0, 0, 0, 0, 0, 0]))

    def close(self):
        self.bus.shutdown()  # close only this diagnostic socket


def validate_disabled(samples, *, allow_latched):
    if set(samples) != set(range(1, 8)):
        raise MotorFeedbackError('Disabled startup requires all seven motors')
    for mid, row in samples.items():
        if row['mode'] != 0:
            raise MotorFeedbackError(f'Motor {mid}: already enabled/non-reset state; startup reset refused')
        if not (math.isfinite(row['vbus']) and 42. <= row['vbus'] <= 52.):
            raise MotorFeedbackError(f'Motor {mid}: abnormal 48 V supply: {row["vbus"]}')
        if not (0 <= row['temperature_c'] < TEMPERATURE_LIMIT_C):
            raise MotorFeedbackError(f'Motor {mid}: unsafe/invalid startup temperature')
        if not (math.isfinite(row['velocity']) and abs(row['velocity']) <= .25
                and math.isfinite(row['position_deg'])):
            raise MotorFeedbackError(f'Motor {mid}: moving/invalid disabled startup feedback')
        flags, fault, warning = row['flags'], row.get('fault', 0), row.get('warning', 0)
        if warning or flags & ~3 or fault & ~6:
            raise MotorFeedbackError(f'Motor {mid}: non-recoverable startup fault: flags={flags}, fault={fault}, warning={warning}')
        if flags:
            expected = (4 if flags & 1 else 0) | (2 if flags & 2 else 0)
            if not allow_latched or fault != expected:
                raise MotorFeedbackError(f'Motor {mid}: startup fault persists/unsupported: flags={flags}, fault={fault}')
        elif fault:
            raise MotorFeedbackError(f'Motor {mid}: detailed fault report remains: {fault}')


def prepare_disabled_startup(life):
    """Once per new lifecycle, then hand off to the unchanged runtime monitor."""
    def check_owner():
        if (threading.get_ident() != life.owner or life.ready or life.enabled
                or life.closing or life.closed or life.monitor is not None
                or getattr(life.robot, '_motor_fault_reason', None)
                or getattr(life.robot, '_emergency_disable_requested', False)):
            raise MotorFeedbackError('Fault acknowledgement is forbidden after startup/enable')
    check_owner()
    if getattr(life, '_disabled_startup_attempted', False):
        raise MotorFeedbackError('Disabled startup may run only once')
    life._disabled_startup_attempted = True
    ids = life.robot.config.motor_can_ids
    if any(tuple(ids[j]) != (i, 0xFD) for i, j in enumerate(JOINTS, 1)):
        raise MotorFeedbackError('Unexpected B601 CAN motor/host IDs')
    from .channel import socketcan_channel
    probe = StartupTelemetry(channel=socketcan_channel(life.robot.config))
    first = None
    cleared = []
    started = time.monotonic()
    def sample(allow_latched, pending_mid=None):
        check_owner()
        rows = probe.sample()
        checked = {i:dict(row) for i,row in rows.items()}
        if pending_mid is not None:
            row = checked[pending_mid]
            if row['flags'] == first[pending_mid]['flags'] and 'fault' not in row:
                # A delayed pre-clear status may outlive its detailed report.
                # This permits waiting only: the raw nonzero flag below still
                # forbids success/enable, and acknowledgement cannot be retried.
                row.update(fault=first[pending_mid]['fault'], warning=0)
            elif (row['flags'] == 0 and row.get('fault') == first[pending_mid]['fault']
                  and not row.get('warning', 0)):
                # Status and detailed fault packets may update independently.
                # Keep waiting on the raw detailed fault; it is not success.
                row['fault'] = 0
        validate_disabled(checked, allow_latched=allow_latched)
        if first is not None and any(abs(rows[i]['position_deg']-first[i]['position_deg']) > .5 for i in rows):
            raise MotorFeedbackError('Arm moved during disabled-startup check')
        return rows
    try:
        first = sample(True)
        life.emit('disabled_startup_observed', motors=first)
        # Require stable disabled feedback before even acknowledging a latch.
        while time.monotonic()-started < .05:
            rows = sample(True)
            if any(rows[i]['flags'] != first[i]['flags'] for i in rows):
                raise MotorFeedbackError('Fault state changed during disabled-startup observation')
            time.sleep(.01)
        for mid in range(1, 8):
            if not first[mid]['flags']:
                continue
            rows = sample(True)  # recheck ALL motors immediately before each write
            if not rows[mid]['flags']:
                raise MotorFeedbackError('Fault changed before startup acknowledgement')
            probe.acknowledge(mid)
            cleared.append(mid)
            life.emit('disabled_startup_fault_acknowledged', motor_id=mid, before=rows[mid], command_type=4)
            deadline = time.monotonic() + .5
            while True:
                after = sample(True, pending_mid=mid)
                if not after[mid]['flags'] and not after[mid].get('fault', 0):
                    break
                if time.monotonic() >= deadline:
                    raise MotorFeedbackError(f'Motor {mid}: fault remains after one acknowledgement; no retry/enable')
                time.sleep(.01)
        stable = time.monotonic()
        while True:
            rows = sample(False)
            if time.monotonic()-stable >= .05:
                break
            time.sleep(.01)
        life.emit('disabled_startup_verified', cleared_motor_ids=cleared, motors=rows, enabled=False)
    except BaseException as exc:
        life.emit('disabled_startup_failed', error=str(exc), cleared_motor_ids=cleared, enabled=False)
        raise
    finally:
        probe.close()
