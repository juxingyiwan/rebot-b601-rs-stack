"""Loaded-position regressions: measured pose is command minus fixed bias."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import dual_control as mod


class LoadedPair:
    def __init__(self,clock,bias):
        self.clock=clock;self.stopped=False
        self.bias={'leader':np.array(bias),'follower':np.array(bias)*.95}
        self.command={r:np.array([0.,5.,13.7,-3.2,-3.4,0.,0.]) for r in self.bias}
        self.pose={r:self.command[r]-self.bias[r] for r in self.bias}
        self.mode='position'
    def request_stop(self):self.stopped=True
    def runtime_exchange(self,op,payloads=None):
        if op=='snapshot':
            return {r:dict(physical=q.tolist(),commanded_physical=self.command[r].tolist(),
                sampled_monotonic=self.clock[0],limits=[[-180.,270.]]*7,
                manual_ready=self.mode=='manual',position_ready=self.mode=='position') for r,q in self.pose.items()}
        if op=='prepare':
            self.pending=payloads
            return {r:dict(prepared=p['epoch']) for r,p in payloads.items()}
        if op=='commit':
            for r,p in self.pending.items():
                self.command[r]=np.array(p['physical'])
                if p['mode']=='position':self.pose[r]=self.command[r]-self.bias[r]
            self.mode=self.pending['leader']['mode']
            return {r:dict(committed=p['epoch'],applied_monotonic=self.clock[0]) for r,p in payloads.items()}
        raise AssertionError(op)


def setup(monkeypatch,bias):
    clock=[1.]
    monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt)))
    pair=LoadedPair(clock,bias)
    return mod.DualRebotControl(pair,alignment_tolerance_deg=[5.]*7),pair,clock


@pytest.mark.parametrize('bias',[[0.]*7,[0.,.6,2.4,2.,0.,0.,0.]])
def test_repeated_hands_off_switches_do_not_accumulate_loaded_position_error(monkeypatch,bias):
    ctl,pair,clock=setup(monkeypatch,bias)
    original={r:q.copy() for r,q in pair.pose.items()}
    for _ in range(5):
        ctl.set_manual_control(True)
        for _ in range(10):
            clock[0]+=.05;ctl.send_manual_action(ctl.get_action())
        ctl.set_manual_control(False)
        for role in original:np.testing.assert_allclose(pair.pose[role],original[role],atol=1e-10)
    assert not pair.stopped


@pytest.mark.parametrize('direction',[-1.,1.])
def test_real_operator_displacement_survives_release_without_adding_bias(monkeypatch,direction):
    ctl,pair,clock=setup(monkeypatch,[0.,.6,2.4,2.,0.,0.,0.])
    original={r:q.copy() for r,q in pair.pose.items()}
    ctl.set_manual_control(True)
    movement=np.array([0.,0.,direction,0.,0.,0.,0.])
    pair.pose['leader']+=movement
    for _ in range(20):
        clock[0]+=.05;ctl.send_manual_action(ctl.get_action())
    ctl.set_manual_control(False)
    for role in original:np.testing.assert_allclose(pair.pose[role],original[role]+movement,atol=1e-10)


def test_distinct_committed_targets_survive_repeated_switches(monkeypatch):
    ctl,pair,clock=setup(monkeypatch,[0.,.6,2.4,2.,0.,0.,0.])
    pair.command['leader'][2]+=.5;pair.pose['leader'][2]+=.5
    original={r:q.copy() for r,q in pair.pose.items()}
    for _ in range(5):
        ctl.set_manual_control(True)
        clock[0]+=.05;ctl.send_manual_action(ctl.get_action())
        ctl.set_manual_control(False)
        for role in original:np.testing.assert_allclose(pair.pose[role],original[role],atol=1e-10)


@pytest.mark.parametrize('bad',['missing_target','stale','failed_prepare'])
def test_invalid_handoff_never_advances_mode_or_anchor(monkeypatch,bad):
    ctl,pair,clock=setup(monkeypatch,[0.]*7)
    original=pair.runtime_exchange
    def exchange(op,payloads=None):
        result=original(op,payloads)
        if op=='snapshot':
            if bad=='missing_target':result['leader'].pop('commanded_physical')
            if bad=='stale':result['leader']['sampled_monotonic']-=1.
        if op=='prepare' and bad=='failed_prepare':result['follower']['prepared']=-1
        return result
    pair.runtime_exchange=exchange
    with pytest.raises((KeyError,mod.CommandRejected)):ctl.begin_manual_control(True)
    assert ctl.mode=='position' and ctl.transition_mode is None
    assert ctl.manual_input_offset is None and ctl.manual_position_offset is None
    assert pair.stopped


def test_no_manual_input_before_settling_and_anchor_is_taken_after_entry(monkeypatch):
    ctl,pair,clock=setup(monkeypatch,[0.,.6,2.4,2.,0.,0.,0.])
    original=pair.command['follower'].copy()
    ctl.begin_manual_control(True)
    with pytest.raises(mod.CommandRejected):ctl.get_action()
    pair.pose['leader'][2]-=.4  # passive entry settling must not command follower motion
    ctl.complete_manual_control()
    clock[0]+=.05;ctl.send_manual_action(ctl.get_action())
    np.testing.assert_allclose(pair.command['follower'],original,atol=1e-10)
