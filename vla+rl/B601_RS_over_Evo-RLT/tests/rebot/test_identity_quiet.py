"""No CAN/device access: disabled-only report transaction failure injection."""
import copy
import pytest

from evo_rlt.adapters.lerobot.rebot import identity_quiet as mod
from evo_rlt.adapters.lerobot.rebot.registered_arm import IdentityMismatchError


class Harness:
    def __init__(self, monkeypatch):
        self.now=0.;self.actions=[];self.events=[];self.probes=0
        self.before={i:dict(mode=0,vbus=48.,temperature_c=30.,velocity=0.,
                            position_deg=0.,flags=0) for i in range(1,8)}
        self.after=copy.deepcopy(self.before)
        self.off_error=False;self.sample_error=False;self.restore_error=False
        self.reads=[];self.cancel=False;self.restore_frame_error=False
        h=self
        class Probe:
            def __init__(self, interface):
                assert interface=='can1';h.probes+=1;self.ordinal=h.probes
            def sample(self):
                h.actions.append(('sample',self.ordinal))
                if h.sample_error and self.ordinal==1:raise RuntimeError('missing fresh')
                if h.restore_error and self.ordinal==2:raise RuntimeError('restore missing')
                if h.restore_frame_error and self.ordinal==2:
                    h.reads.append((h.now,IdentityMismatchError('late bad uid',{})))
                return h.before if self.ordinal==1 else h.after
            def _send(self, kind, mid, payload):
                assert kind==24 and payload==bytes([1,2,3,4,5,6,0,0])
                h.actions.append(('off',mid))
                if h.off_error:raise RuntimeError('send failed')
            def close(self):h.actions.append(('close',self.ordinal))
        monkeypatch.setattr(mod,'StartupTelemetry',Probe)
        monkeypatch.setattr(mod.time,'monotonic',lambda:self.now)
        monkeypatch.setattr(mod.time,'sleep',self.sleep)
        monkeypatch.setattr(mod.select,'select',self.select)
    def sleep(self,duration):self.now+=duration
    def select(self,r,w,e,timeout):
        if self.reads and self.reads[0][0]<=self.now+timeout:
            self.now=max(self.now,self.reads[0][0]);return r,[],[]
        self.now+=timeout;return [],[],[]
    def receive(self):
        _,value=self.reads.pop(0);self.now+=.000001
        if isinstance(value,BaseException):raise value
        return value
    def check(self):
        if self.cancel:raise RuntimeError('cancelled')
    def emit(self,event,**kwargs):self.events.append((event,kwargs))
    def context(self):
        return mod.paused_reports('can1',object(),self.receive,check=self.check,emit=self.emit)


def test_verified_disabled_quiet_query_and_fresh_restoration(monkeypatch):
    h=Harness(monkeypatch);h.reads=[(.05,True),(.08,False)]
    with h.context():
        assert h.now>=.214 and h.probes==1
        assert [x for x in h.actions if x[0]=='off']==[('off',i) for i in range(1,8)]
        assert ('close',1) in h.actions
        h.actions.append(('identity',))
    assert h.actions.index(('identity',))<h.actions.index(('sample',2))
    assert [e[0] for e in h.events]==['identity_reports_paused','identity_reports_restored']


@pytest.mark.parametrize('fault',['enabled','missing','cancelled'])
def test_no_pause_or_query_without_disabled_admission(monkeypatch,fault):
    h=Harness(monkeypatch)
    if fault=='enabled':h.before[3]['mode']=2
    if fault=='missing':h.sample_error=True
    if fault=='cancelled':h.cancel=True
    with pytest.raises(RuntimeError):
        with h.context():pytest.fail('query admitted')
    assert not any(a[0]=='off' for a in h.actions)
    assert h.probes==int(fault!='cancelled')


def test_continued_periodic_traffic_fails_before_query_and_restores(monkeypatch):
    h=Harness(monkeypatch);h.reads=[(.15,True)]
    with pytest.raises(RuntimeError,match='continued after OFF'):
        with h.context():pytest.fail('query admitted')
    assert ('sample',2) in h.actions


@pytest.mark.parametrize('when',['settling','quiet','query','restore'])
def test_bad_uid_is_never_hidden_by_pause_or_restoration(monkeypatch,when):
    h=Harness(monkeypatch);error=IdentityMismatchError('bad uid',{'observed_uid':'7fff80247fff012c'})
    if when in ('settling','quiet'):h.reads=[(.05 if when=='settling' else .15,error)]
    if when=='restore':h.restore_frame_error=True
    with pytest.raises(IdentityMismatchError) as caught:
        with h.context():
            if when=='query':raise error
            assert when=='restore'
    if when!='restore':assert caught.value is error
    assert ('sample',2) in h.actions


@pytest.mark.parametrize('fault',['send','restore','moved','enabled_after'])
def test_partial_send_or_bad_restoration_cannot_authorize_motion(monkeypatch,fault):
    h=Harness(monkeypatch)
    if fault=='send':h.off_error=True
    if fault=='restore':h.restore_error=True
    if fault=='moved':h.after[2]['position_deg']=.6
    if fault=='enabled_after':h.after[2]['mode']=2
    with pytest.raises(RuntimeError):
        with h.context():assert fault!='send'
    assert ('sample',2) in h.actions and ('close',2) in h.actions


def test_original_mismatch_evidence_survives_restore_failure(monkeypatch):
    h=Harness(monkeypatch);h.restore_error=True
    error=IdentityMismatchError('bad uid',{'motor_id':3})
    with pytest.raises(IdentityMismatchError) as caught:
        with h.context():raise error
    assert caught.value is error and caught.value.evidence=={'motor_id':3}
    assert h.events[-1][0]=='identity_report_restore_failed'
