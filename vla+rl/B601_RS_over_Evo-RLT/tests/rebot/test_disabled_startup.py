"""Replay disabled CAN I/O; these tests never construct a real CAN socket."""
from collections import deque
import math
import struct
import sys
import threading
from types import SimpleNamespace as NS

import pytest

from evo_rlt.adapters.lerobot.rebot import disabled_startup as mod
from evo_rlt.adapters.lerobot.rebot.feedback import MotorFeedbackError
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.lifecycle import ReleaseGuard, CommandRejected


@pytest.fixture
def rig(monkeypatch):
    def message(arbitration_id=0, is_extended_id=False, data=b'', timestamp=0, is_error_frame=False):
        return NS(arbitration_id=arbitration_id, is_extended_id=is_extended_id, data=bytes(data),
                  timestamp=timestamp, is_error_frame=is_error_frame, is_rx=True,
                  is_remote_frame=False, dlc=len(data))
    can = NS(Message=message, Bus=None)
    monkeypatch.setitem(sys.modules, 'can', can)
    clock = NS(now=1000.)
    def sleep(seconds): clock.now += seconds
    monkeypatch.setattr(mod, 'time', NS(time=lambda: clock.now, monotonic=lambda: clock.now, sleep=sleep))
    state = NS(flags=[1,1,1,2,3,3,2], mode=0, vbus=48., temp=28., vel=0.,
               fault_override=None, warning=0, missing=None, stale=False, error=False,
               persistent=False, fail_send=False, fault_after_clear=False,
               frames=deque(), sent=[], closed=False, samples=0, events=[], drift=0., report_interval=1,
               clear_delay_samples=0, pending={}, detail_delay_samples=0, detail_pending={})
    def response(kind, mid, data, extra=0):
        return can.Message(arbitration_id=(kind << 24)|(extra << 16)|(mid << 8)|0xFD,
                           is_extended_id=True, data=data, timestamp=clock.now-(1 if state.stale else 0))
    class Bus:
        def send(self, msg, timeout):
            typ=msg.arbitration_id >> 24;mid=msg.arbitration_id & 255
            state.sent.append((typ,mid,bytes(msg.data)))
            if typ==17:
                assert bytes(msg.data)==bytes.fromhex('1c70000000000000')
                if mid != state.missing:
                    state.frames.append(response(17,mid,bytes.fromhex('1c700000')+struct.pack('<f',state.vbus)))
            elif typ==24:
                assert bytes(msg.data)==bytes([1,2,3,4,5,6,1,0])
                if mid==1:state.samples+=1
                if mid==state.missing:return
                if mid in state.pending:
                    state.pending[mid]-=1
                    if state.pending[mid]<=0:
                        state.flags[mid-1]=0
                        del state.pending[mid]
                # Same status encoding as the captured RS-06 / RS-00 frames.
                vmax=50 if mid<=3 else 33
                p=int(((state.drift*state.samples)/180*math.pi+4*math.pi)/(8*math.pi)*65535)
                v=int((state.vel/vmax+1)/2*65535)
                data=p.to_bytes(2,'big')+v.to_bytes(2,'big')+bytes.fromhex('7fff')+int(state.temp*10).to_bytes(2,'big',signed=True)
                flags=state.flags[mid-1]
                state.frames.append(response(2,mid,data,(state.mode << 6)|flags))
                fault=state.fault_override if state.fault_override is not None else (4 if flags&1 else 0)|(2 if flags&2 else 0)
                if mid in state.detail_pending:
                    remaining, old_fault=state.detail_pending[mid]
                    fault=old_fault
                    if remaining<=1:del state.detail_pending[mid]
                    else:state.detail_pending[mid]=(remaining-1,old_fault)
                if (fault or state.warning) and (state.samples-1) % state.report_interval == 0:
                    state.frames.append(response(21,mid,fault.to_bytes(4,'little')+state.warning.to_bytes(4,'little')))
                if state.error:state.frames.append(can.Message(is_error_frame=True))
            elif typ==4:
                assert bytes(msg.data)==bytes([1,0,0,0,0,0,0,0])
                if state.fail_send:raise OSError('injected send failure')
                if state.detail_delay_samples:
                    flag=state.flags[mid-1]
                    state.detail_pending[mid]=(state.detail_delay_samples,(4 if flag&1 else 0)|(2 if flag&2 else 0))
                if not state.persistent:
                    if state.clear_delay_samples:state.pending[mid]=state.clear_delay_samples
                    else:state.flags[mid-1]=0
                if state.fault_after_clear:state.flags[0]=16
            else:raise AssertionError('Forbidden CAN command '+str(typ))
        def recv(self, timeout):
            sleep(.0001)
            if state.frames:return state.frames.popleft()
            sleep(timeout)
        def shutdown(self):state.closed=True
    def open_bus(**kw):
        state.bus_options=kw
        return Bus()
    monkeypatch.setattr(can, 'Bus', open_bus)
    robot=NS(config=NS(port='can0', can_adapter='socketcan', motor_can_ids={j:(i,0xFD) for i,j in enumerate(JOINTS,1)}))
    life=NS(owner=threading.get_ident(), ready=False, enabled=[], closing=False, closed=False,
            monitor=None, robot=robot, emit=lambda event,**fields: state.events.append((event,fields)))
    return life,state


def clears(state):return [mid for typ,mid,data in state.sent if typ==4]


def test_recorded_fault_combination_recovers_once_without_motion(rig):
    life,state=rig
    mod.prepare_disabled_startup(life)
    assert clears(state)==list(range(1,8))
    assert set(typ for typ,_,_ in state.sent)=={4,17,24}
    assert state.flags==[0]*7 and state.closed
    assert state.events[-1][0]=='disabled_startup_verified'
    assert state.events[-1][1]['enabled'] is False
    assert not life.enabled and not life.ready and life.monitor is None
    with pytest.raises(MotorFeedbackError,match='only once'):mod.prepare_disabled_startup(life)


def test_healthy_startup_never_sends_fault_reset(rig):
    life,state=rig;state.flags=[0]*7
    mod.prepare_disabled_startup(life)
    assert not clears(state)
    assert state.events[-1][0]=='disabled_startup_verified'


def test_idle_queue_is_drained_before_requests_and_unused_broadcasts_filtered(rig):
    _,state=rig;state.flags=[0]*7
    probe=mod.StartupTelemetry()
    for _ in range(100):
        state.frames.append(NS(is_error_frame=False))
    sample=probe.sample()
    mod.validate_disabled(sample,allow_latched=False)
    assert state.bus_options['can_filters']==[
        dict(can_id=(kind<<24)|0xFD,can_mask=0x1F0000FF,extended=True) for kind in (2,17,21)]
    assert set(typ for typ,_,_ in state.sent)=={17,24}
    assert not clears(state)


@pytest.mark.parametrize('error',[False,True])
def test_queued_can_error_or_unbounded_backlog_stops_before_new_requests(rig,error):
    _,state=rig;probe=mod.StartupTelemetry()
    for _ in range(1000):state.frames.append(NS(is_error_frame=error))
    with pytest.raises(MotorFeedbackError,match='queued|queue'):
        probe.sample()
    assert not state.sent


def test_rate_limited_detailed_reports_remain_usable_only_with_fresh_status(rig):
    life,state=rig;state.report_interval=4
    mod.prepare_disabled_startup(life)
    assert clears(state)==list(range(1,8))
    assert state.events[-1][0]=='disabled_startup_verified'


def test_acknowledgement_waits_for_delayed_status_without_resending(rig):
    life,state=rig;state.clear_delay_samples=3;state.report_interval=4
    mod.prepare_disabled_startup(life)
    assert clears(state)==list(range(1,8))
    assert state.events[-1][0]=='disabled_startup_verified'


def test_healthy_status_with_old_detailed_fault_is_not_success(rig):
    life,state=rig;state.detail_delay_samples=3
    mod.prepare_disabled_startup(life)
    assert clears(state)==list(range(1,8))
    assert not state.detail_pending
    assert state.events[-1][0]=='disabled_startup_verified'


def test_expired_detailed_reports_do_not_authorize_clear(rig):
    life,state=rig;state.report_interval=10000
    probe=mod.StartupTelemetry()
    probe.sample()
    mod.time.sleep(.6)
    with pytest.raises(MotorFeedbackError):
        rows=probe.sample()
        mod.validate_disabled(rows,allow_latched=True)
    assert not clears(state)


@pytest.mark.parametrize('field,value',[
    ('mode',2),('mode',1),('vbus',20.),('vbus',56.),('vbus',float('nan')),
    ('temp',70.),('temp',-2.),('vel',.5),('drift',1.),('missing',7),('stale',True),
    ('error',True),('fault_override',16),('fault_override',0),('warning',1),
])
def test_unsafe_or_incomplete_feedback_never_cleared(rig,field,value):
    life,state=rig;setattr(state,field,value)
    with pytest.raises(MotorFeedbackError):mod.prepare_disabled_startup(life)
    assert not clears(state) and state.closed
    assert state.events[-1][0]=='disabled_startup_failed'


@pytest.mark.parametrize('flag',[4,8,16,32])
def test_temperature_encoder_stall_uncalibrated_flags_not_cleared(rig,flag):
    life,state=rig;state.flags[6]=flag
    with pytest.raises(MotorFeedbackError):mod.prepare_disabled_startup(life)
    assert not clears(state)


@pytest.mark.parametrize('field',['persistent','fail_send','fault_after_clear'])
def test_no_retry_or_enable_if_acknowledgement_fails(rig,field):
    life,state=rig;setattr(state,field,True)
    with pytest.raises((MotorFeedbackError,OSError)):mod.prepare_disabled_startup(life)
    assert clears(state)==[1]
    assert state.events[-1][0]=='disabled_startup_failed'
    assert state.closed and not life.enabled


@pytest.mark.parametrize('field,value', [('ready',True),('enabled',['joint1']),('closing',True),('closed',True),('monitor',object()),('owner',-1)])
def test_cannot_recover_during_session_or_shutdown(rig,field,value):
    life,state=rig;setattr(life,field,value)
    with pytest.raises(MotorFeedbackError):mod.prepare_disabled_startup(life)
    assert not state.sent


def test_driver_clear_error_rejected_even_during_enable(rig):
    life,state=rig;life.enable_authorized=True
    guard=ReleaseGuard(NS(clear_error=lambda: state.sent.append('unsafe')),life)
    with pytest.raises(CommandRejected):guard.clear_error()
    assert not state.sent


def test_missing_detailed_report_cannot_be_treated_as_recoverable(rig):
    life,state=rig;state.fault_override=0
    with pytest.raises(MotorFeedbackError):mod.prepare_disabled_startup(life)
    assert not clears(state)
