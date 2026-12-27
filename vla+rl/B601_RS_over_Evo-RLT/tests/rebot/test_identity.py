"""Replay raw CAN frames and lost reads; never open a real CAN socket."""
from collections import Counter
import socket
import struct

import pytest

from evo_rlt.adapters.lerobot.rebot import registered_arm as mod
from evo_rlt.adapters.lerobot.rebot.dual_session import ArmOwner, DualArmSession
from tests.rebot.test_owner_session import simulated_arm, rows, assert_parked


UIDS = {str(i): bytes([i] * 8).hex() for i in range(1, 8)}
ARM = dict(role='leader', interface='can1', motor_identities=UIDS)


def frame(mid, uid=None, aid=None, dlc=8):
    return struct.pack('=IB3x8s', 0x800000fe | (mid << 8) if aid is None else aid,
                       dlc, bytes.fromhex(uid or UIDS[str(mid)]))


class ReplayBus:
    def __init__(self, monkeypatch, on_send=None):
        self.now = 0.; self.pending = []; self.sent = []; self.counts = Counter(); self.closed = False
        self.events = []; self.on_send = on_send or (lambda mid, n: [(0.01, frame(mid), 0)])
        from contextlib import nullcontext
        from evo_rlt.adapters.lerobot.rebot import identity_quiet
        monkeypatch.setattr(identity_quiet, 'paused_reports', lambda *a, **k: nullcontext())
        monkeypatch.setattr(mod.time, 'monotonic', lambda: self.now)
        monkeypatch.setattr(mod.select, 'select', self.select)
        monkeypatch.setattr(mod.socket, 'socket', self.open)
        monkeypatch.setattr(mod, 'link_snapshot', lambda _: 7)

    def open(self, family, kind, protocol):
        assert (family, kind, protocol) == (socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        return self
    def __enter__(self): return self
    def __exit__(self, *_): self.closed = True
    def bind(self, address): assert address == ('can1',)
    def setblocking(self, value): assert value is False
    def send(self, packet):
        aid, dlc, payload = struct.unpack('=IB3x8s', packet)
        mid = aid & 255
        assert aid == 0x8000fd00 | mid and 1 <= mid <= 7
        assert dlc == 8 and payload == bytes(8)  # No enable/disable/target/zero-write operation.
        self.sent.append(mid); self.counts[mid] += 1
        self.pending += [(self.now + delay, raw, flags) for delay, raw, flags in self.on_send(mid, self.counts[mid])]
        self.pending.sort(key=lambda x:x[0])
        return len(packet)
    def select(self, readers, writers, errors, timeout):
        if self.pending and self.pending[0][0] <= self.now + timeout:
            self.now = max(self.now, self.pending[0][0])
            return readers, [], []
        self.now += timeout
        return [], [], []
    def recvmsg(self, size):
        assert size == 16 and self.pending[0][0] <= self.now
        _, raw, flags = self.pending.pop(0); self.now += 0.000001
        return raw, [], flags, ('can1',)
    def emit(self, kind, **fields): self.events.append(dict(event=kind, **fields))
    def verify(self, **kwargs): return mod.verify_live_identity(ARM, event=self.emit, **kwargs)


@pytest.mark.parametrize('lost', [1, 2])
def test_lost_first_reads_recover_but_still_require_two_rounds(monkeypatch, lost):
    bus = ReplayBus(monkeypatch, lambda mid,n: [] if mid == 5 and n <= lost else [(0.01, frame(mid), 0)])
    actual = bus.verify()
    assert actual == {mid:[[uid],[uid]] for mid,uid in UIDS.items()}
    assert bus.counts[5] == 2 + lost and all(bus.counts[i] == 2 for i in [1,2,3,4,6,7])
    retries = [e for e in bus.events if e.get('status') == 'missing']
    assert len(retries) == lost and all(e['retry_pending'] for e in retries)
    assert bus.closed and bus.now < mod.IDENTITY_DEADLINE_SECONDS


def test_second_round_also_retries_instead_of_reusing_first_round(monkeypatch):
    bus = ReplayBus(monkeypatch, lambda mid,n: [] if mid == 5 and n in (2,3) else [(0.01, frame(mid), 0)])
    bus.verify()
    assert bus.counts[5] == 4
    assert [(e['round'], e['attempt']) for e in bus.events if e.get('status') == 'missing'] == [(2,1),(2,2)]


def test_missing_motor_exhausts_finite_reads_and_reports_empty_rounds(monkeypatch):
    bus = ReplayBus(monkeypatch, lambda mid,n: [] if mid == 5 else [(0.01, frame(mid), 0)])
    with pytest.raises(RuntimeError, match=r'leader/5:.*missing_reply.*observed_rounds=\[\[\], \[\]\]'):
        bus.verify()
    assert bus.counts[5] == 6 and bus.closed
    assert bus.events[-1]['reason'] == 'missing_reply'
    assert bus.events[-1]['expected_uid'] == UIDS['5']


@pytest.mark.parametrize('case', ['wrong', 'correct_then_wrong', 'missing_then_wrong', 'queued_wrong', 'other_motor_wrong'])
def test_mismatch_never_retries_until_a_good_reply(monkeypatch, case):
    wrong = '1234567890abcdef'
    def replies(mid, n):
        if mid != 5: return [(0.01, frame(mid), 0)]
        if case == 'missing_then_wrong' and n == 1: return []
        if case == 'correct_then_wrong': return [(0.01, frame(mid), 0), (.10, frame(mid, wrong), 0)]
        return [(0.01, frame(6 if case == 'other_motor_wrong' else mid, wrong), 0)]
    bus = ReplayBus(monkeypatch, replies)
    if case == 'queued_wrong': bus.pending.append((0., frame(5, wrong), 0))
    with pytest.raises(RuntimeError, match='identity mismatch.*observed=1234567890abcdef.*no retry'):
        bus.verify()
    assert bus.counts[5] == (0 if case == 'queued_wrong' else 2 if case == 'missing_then_wrong' else 1)
    assert not bus.counts[7] and bus.closed
    assert any(e['event'] == 'identity_mismatch' for e in bus.events)


def test_queued_good_reply_and_noise_do_not_count_as_a_fresh_round(monkeypatch):
    def noise(mid, n):
        return [(0., frame(mid, '1234567890abcdef'), socket.MSG_DONTROUTE),
                (0., frame(mid), socket.MSG_TRUNC), (0., frame(mid, dlc=7), 0),
                (0., frame(mid, aid=0x820000fe | mid << 8), 0)]
    bus = ReplayBus(monkeypatch, noise)
    bus.pending.append((0., frame(5), 0))
    with pytest.raises(RuntimeError, match='missing_reply'): bus.verify()
    assert len(bus.sent) == 42 and bus.now < 12 and bus.closed


@pytest.mark.parametrize('header', [0x000005fd, 0x000105fe])
def test_non_uid_header_cannot_override_or_substitute_identity(monkeypatch, header):
    status_shaped = '80007ffd7fff012c'
    def replies(mid, n):
        noise = [(0., frame(5, status_shaped, aid=0x80000000 | header), 0)]
        return noise + [(0.01, frame(mid), 0)]
    bus = ReplayBus(monkeypatch, replies)
    assert bus.verify() == {mid:[[uid],[uid]] for mid,uid in UIDS.items()}
    ignored = [e for e in bus.events if e['event'] == 'identity_frame_ignored']
    assert len(ignored) == 14
    assert all(e['can_id'] == f'0x{header:08x}' and
               e['observed_payload'] == status_shaped for e in ignored)
    assert not any(e['event'] == 'identity_mismatch' for e in bus.events)


def test_host_address_traffic_without_uid_reply_still_fails_closed(monkeypatch):
    bus = ReplayBus(monkeypatch, lambda mid,n:
                    [(0., frame(mid, aid=0x800000fd | mid << 8), 0)])
    with pytest.raises(RuntimeError, match='missing_reply'):
        bus.verify()
    assert len(bus.sent) == 42 and bus.closed


def test_status_shaped_payload_on_real_uid_header_is_never_ignored(monkeypatch):
    wrong = '80007ffd7fff012c'
    bus = ReplayBus(monkeypatch, lambda mid,n:
                    [(0.01, frame(mid, wrong if mid == 5 else None), 0)])
    with pytest.raises(RuntimeError, match='identity mismatch.*can_id=0x000005fe.*no retry'):
        bus.verify()
    assert bus.counts[5] == 1 and bus.closed
    event = next(e for e in bus.events if e['event'] == 'identity_mismatch')
    assert event['observed_uid'] == wrong and event['can_id'] == '0x000005fe'
    assert event['dlc'] == 8 and event['rx_flags'] == 0


def test_observed_motor6_malformed_uid_preserves_raw_packet_without_retry(monkeypatch):
    wrong='800380027fff014a'
    bus=ReplayBus(monkeypatch,lambda mid,n:[(.01,frame(mid,wrong if mid==6 else None),0)])
    with pytest.raises(mod.IdentityMismatchError) as caught:bus.verify()
    e=caught.value.evidence
    assert e['motor_id']==6 and e['observed_uid']==wrong
    assert e['can_id']=='0x000006fe'
    assert e['recent_frames'][-1]['packet_hex']==frame(6,wrong).hex()
    assert len(e['recent_frames'])<=64 and bus.counts[6]==1 and bus.counts[7]==0


def test_preflight_persists_non_retriable_identity_failure(tmp_path,monkeypatch):
    import json
    from contextlib import nullcontext
    from evo_rlt.adapters.lerobot.rebot import maintenance
    monkeypatch.setattr(maintenance,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(maintenance,'require_hardware_available',lambda _:None)
    monkeypatch.setattr(maintenance,'control_locks',nullcontext)
    monkeypatch.setattr(maintenance,'registration',lambda role:role)
    calls=[]
    def failed(role):
        calls.append(role)
        raise mod.IdentityMismatchError('bad uid',dict(observed_uid='800380027fff014a'))
    monkeypatch.setattr(maintenance,'read_only_health',failed)
    with pytest.raises(mod.IdentityMismatchError):maintenance.preflight()
    files=list((tmp_path/'runs/rebot_preflight').glob('*/identity_failure.json'))
    assert len(files)==1 and calls==['follower']
    assert json.loads(files[0].read_text())['motion_admitted'] is False


@pytest.mark.parametrize('when', ['before_open', 'during_missing'])
def test_cancel_prevents_further_requests_before_any_driver_can_open(monkeypatch, when):
    bus = ReplayBus(monkeypatch, lambda mid,n: [])
    with pytest.raises(RuntimeError, match='cancelled before motor connection'):
        bus.verify(cancelled=lambda: when == 'before_open' or bus.now >= .1)
    assert len(bus.sent) == (0 if when == 'before_open' else 1)


def test_total_deadline_is_bounded_even_if_process_is_delayed(monkeypatch):
    bus = ReplayBus(monkeypatch, lambda mid,n: [])
    monkeypatch.setattr(mod, 'IDENTITY_DEADLINE_SECONDS', .3)
    with pytest.raises(RuntimeError, match='deadline'): bus.verify()
    assert len(bus.sent) == 2 and bus.closed


def identity_journal_plant(spec, emit):
    robot = simulated_arm(spec, emit)  # Enforces kernel CAN/device isolation.
    robot.sft_home.emit('identity_query_result', role=spec.role, interface=spec.interface,
                       motor_id=5, round=2, attempt=2, replies=[UIDS['5']], status='received')
    robot.sft_home.emit('arm_identity_verified', role=spec.role, interface=spec.interface)
    return robot


def test_owner_persists_identity_events_with_duplicate_context_fields(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path/'home'))
    specs=[ArmOwner(role, port, identity_journal_plant) for role,port in [('leader','can1'),('follower','can0')]]
    with DualArmSession(specs, project=tmp_path/'project', output_dir=tmp_path/'trace'): pass
    for role in ['leader','follower']:
        trace=rows(tmp_path/'trace', role)
        query=next(e for e in trace if e['event']=='identity_query_result')
        assert query['attempt']==2 and query['role']==role and query['replies']==[UIDS['5']]
        assert len([e for e in trace if e['event']=='arm_identity_verified'])==1
        assert_parked(trace)


def test_observed_correct_then_status_uid_fails_without_retry(monkeypatch):
    wrong = '7fff80247fff012c'
    bus = ReplayBus(monkeypatch, lambda mid,n:
                    [(.01, frame(mid), 0)] +
                    ([(.010146891, frame(mid,wrong),0)] if mid==3 else []))
    with pytest.raises(mod.IdentityMismatchError) as caught:
        bus.verify()
    assert caught.value.evidence['observed_uid'] == wrong
    assert bus.counts[3] == 1 and bus.counts[4] == 0
    assert caught.value.evidence['recent_frames'][-1]['packet_hex'] == frame(3,wrong).hex()


def test_can_error_frame_cannot_be_silently_ignored(monkeypatch):
    bus = ReplayBus(monkeypatch, lambda mid,n:
                    [(0.,frame(mid,aid=0x20000004),0),(.01,frame(mid),0)])
    with pytest.raises(RuntimeError, match='CAN error frame'):
        bus.verify()
    assert bus.sent == [1]
