"""Dynamic lag is checked against each owner's goal, not handoff alignment."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import dual_control as mod
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot import test_control as fixtures


class OwnerPair:
    """Actual runtime prepare/commit guards around a deterministic lag plant."""
    def __init__(self):
        self.states={};self.runtimes={};self.bias={r:np.zeros(7) for r in ('leader','follower')}
        self.stopped=False;self.prepares=0
        for role in self.bias:
            robot,state=fixtures.plant()
            self.states[role]=state;self.runtimes[role]=mod.B601ArmRuntime(robot,role)
    def request_stop(self):self.stopped=True
    def runtime_exchange(self,op,payloads=None):
        if op=='snapshot':return {r:rt.snapshot() for r,rt in self.runtimes.items()}
        if op=='prepare':self.prepares+=1
        result={r:getattr(rt,op)(**payloads[r]) for r,rt in self.runtimes.items()}
        if op=='commit':
            for r,rt in self.runtimes.items():self.states[r]['physical']=rt.target-self.bias[r]
        return result


def clocked(monkeypatch):
    clock=[1.]
    timing=NS(monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt))
    monkeypatch.setattr(mod,'time',timing);monkeypatch.setattr(fixtures,'time',timing)
    return clock


@pytest.mark.parametrize('lag',[.527,6.])
def test_policy_replay_survives_dynamic_gripper_gap_with_real_owner_guards(monkeypatch,lag):
    clock=clocked(monkeypatch);pair=OwnerPair();events=[]
    control=mod.DualRebotControl(pair,max_speed_deg_s=12.,event=lambda kind,**kw:events.append(dict(event=kind,**kw)))
    goal=np.zeros(7);goal[6]=20.
    for _ in range(20):
        clock[0]+=.1;control.send_policy_action(mod.physical_to_action(goal))
    pair.bias['follower'][6]=lag
    for _ in range(12):
        clock[0]+=.1;control.send_policy_action(mod.physical_to_action(goal))
        np.testing.assert_array_equal(pair.runtimes['leader'].target,pair.runtimes['follower'].target)
    assert not pair.stopped
    assert pair.states['leader']['physical'][6]-pair.states['follower']['physical'][6]==pytest.approx(lag)
    telemetry=[e for e in events if e['event']=='policy_target'][-1]
    assert telemetry['measured_gap_deg'][6]==pytest.approx(lag)
    assert telemetry['tracking_error_deg']['follower'][6]==pytest.approx(lag)


@pytest.mark.parametrize('role',['leader','follower'])
@pytest.mark.parametrize('axis,error',[(0,5.01),(6,15.01)])
def test_policy_rejects_real_tracking_fault_before_another_transaction(monkeypatch,role,axis,error):
    clock=clocked(monkeypatch);pair=OwnerPair();control=mod.DualRebotControl(pair)
    control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    pair.states[role]['physical'][axis]=-error
    before=pair.prepares;clock[0]+=.1
    with pytest.raises(CommandRejected,match='tracking'):
        control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    assert pair.stopped and pair.prepares==before


@pytest.mark.parametrize('gap,allowed',[(.527,True),(5.,True),(5.001,False)])
def test_initial_policy_admission_uses_requested_five_degree_jaw_alignment(monkeypatch,gap,allowed):
    clocked(monkeypatch);pair=fixtures.MemorySession();pair.poses['leader'][6]=gap
    control=mod.DualRebotControl(pair)
    if allowed:control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    else:
        with pytest.raises(CommandRejected,match='gripper'):control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    assert pair.stopped is not allowed


def test_switch_waits_for_lag_without_replacing_committed_targets(monkeypatch):
    clock=clocked(monkeypatch);pair=fixtures.MemorySession();events=[]
    control=mod.DualRebotControl(pair,event=lambda kind,**kw:events.append(dict(event=kind,**kw)))
    control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    pair.poses['leader'][6]=5.2
    original=pair.runtime_exchange
    def settles(op,payloads=None):
        if op=='snapshot' and clock[0]>=1.08:pair.poses['leader'][6]=4.9
        return original(op,payloads)
    pair.runtime_exchange=settles
    control.set_manual_control(True)
    assert clock[0]>=1.08 and not pair.stopped and control.mode=='manual'
    assert any(e['event']=='handoff_alignment_wait' for e in events)
    assert pair.commands[-1]['leader']['physical']==pair.commands[-1]['follower']['physical']==[0.]*7


def test_persistent_misalignment_cannot_become_a_mode_switch(monkeypatch):
    clock=clocked(monkeypatch);pair=fixtures.MemorySession();control=mod.DualRebotControl(pair)
    control.send_policy_action(mod.physical_to_action(np.zeros(7)))
    pair.poses['leader'][6]=5.2;before=len(pair.commands)
    with pytest.raises(CommandRejected,match='gripper'):control.set_manual_control(True)
    assert 3.<=clock[0]<3.1 and pair.stopped
    assert control.mode=='position' and control.transition_mode is None and len(pair.commands)==before
