"""Thermal return and driver disable are separate, including return cleanup."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import dual_control,manual_control,feedback,record_trial
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,ThermalReturnRequired
from tests.rebot.test_formal_guidance import runtime,enter


@pytest.mark.parametrize('temperature',[65.,69.99])
def test_soft_threshold_retains_driver_torque_but_requests_automatic_home(temperature):
    feedback.check_temperatures({'elbow_flex':temperature})
    with pytest.raises(ThermalReturnRequired):manual_control.thermal_pretrip(temperature,'manual')
    manual_control.thermal_pretrip(temperature,'return_hold')


@pytest.mark.parametrize('phase',['manual','return_hold','fault_hold'])
def test_seventy_is_a_hard_trip_even_during_homing_or_hold(phase):
    with pytest.raises(feedback.MotorFeedbackError):feedback.check_temperatures({'elbow_flex':70.})
    with pytest.raises(feedback.MotorFeedbackError):manual_control.thermal_pretrip(70.,phase)


def test_both_owners_capture_before_shared_stop_without_operator_confirmation():
    order=[]
    def exchange(op,payload):
        assert op=='capture_hold' and set(payload)=={'leader','follower'}
        assert all(isinstance(p['reason'],ThermalReturnRequired) for p in payload.values())
        order.append('both-captured')
    session=NS(ready=True,runtime_exchange=exchange,request_stop=lambda:order.append('stop'))
    control=record_trial.TrialControl(session,on_fault=lambda why:pytest.fail('65C needs no fresh Enter'))
    with pytest.raises(ThermalReturnRequired):
        control._guarded(lambda:(_ for _ in ()).throw(ThermalReturnRequired('65 C')))
    assert order==['both-captured','stop']


def test_hard_trip_takes_precedence_over_other_arm_soft_trip(monkeypatch):
    monkeypatch.setattr(dual_control.time,'monotonic',lambda:10.)
    rows={r:dict(physical=[0.]*7,sampled_monotonic=10.,health=dict(temperature_max=t))
        for r,t in [('leader',65.),('follower',70.)]}
    operations=[]
    session=NS(ready=True,runtime_exchange=lambda op:rows,request_stop=lambda:operations.append('stop'))
    control=record_trial.TrialControl(session,on_fault=lambda why:pytest.fail('hard trip cannot wait for Enter'))
    with pytest.raises(feedback.MotorFeedbackError):control._guarded(control._snapshots)
    assert operations==['stop']


def test_thermal_capture_settles_then_authorizes_existing_native_home(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    state['temperature']=65.;clock[0]+=.02;rt.tick()
    assert rt.snapshot()['thermal_return_requested'] and rt.snapshot()['protective_hold']
    start=clock[0];rt.prepare_shutdown()
    assert clock[0]-start>=3. and rt.home_authorized
    assert not getattr(rt.robot,'_native_home_inhibited',False)
    np.testing.assert_array_equal(rt.robot.sft_home.hold_target,rt.last_frame[0])


def test_thermal_policy_cannot_clear_a_preexisting_nonthermal_fault(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    rt.capture_hold(reason=CommandRejected('unsettled external motion'))
    rt.capture_hold(reason=ThermalReturnRequired('65 C'))
    assert not rt.thermal_return_requested
    rt.prepare_shutdown(rt.fault)
    assert rt.robot._native_home_inhibited and not rt.home_authorized


def test_seventy_during_thermal_capture_prevents_home_authorization(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    rt.capture_hold(reason=ThermalReturnRequired('65 C'))
    state['temperature']=70.
    with pytest.raises(feedback.MotorFeedbackError):rt.prepare_shutdown()
    assert not rt.home_authorized


def test_old_expiry_metadata_cannot_interrupt_manual_control(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    rt.qualification['expires_at']=0.
    clock[0]+=366*86400
    rt._fresh_calibration()
    rt.qualification['identified_at']=clock[0]+1.
    with pytest.raises(CommandRejected,match='future'):rt._fresh_calibration()


def test_terminal_wait_at_normal_end_also_obeys_automatic_thermal_return(tmp_path,monkeypatch):
    temperatures=iter([35.,65.]);order=[]
    def exchange(op,payload=None):
        if op=='snapshot':
            return {'leader':dict(hold_ready=True,health=dict(temperature_max=next(temperatures))),
                'follower':dict(health=dict(temperature_max=30.))}
        assert op!='authorize_home','65C return must not require a fresh terminal acknowledgement'
        order.append(op)
    session=NS(ready=True,closed=False,runtime_exchange=exchange)
    pair=record_trial.TrialController([],{},tmp_path,manual_enabled=True)
    pair.session=session
    pair.control=NS(_automatic_thermal_return=lambda exc:order.append('automatic-return'))
    monkeypatch.setattr(record_trial,'confirm_enter',lambda msg,heartbeat:heartbeat())
    try:
        with pytest.raises(ThermalReturnRequired):pair.capture_for_home()
        assert order==['capture_hold','automatic-return']
    finally:pair.command_journal.close()


def test_robstride_uint16_sentinel_filtered_without_masking_overheat():
    temps = {'shoulder_lift': 6533.6, 'elbow_flex': 40.0}
    valid, glitches = feedback.filter_temperatures(temps)
    assert 'shoulder_lift' in glitches and valid == {'elbow_flex': 40.0}
    feedback.check_temperatures(temps)
    with pytest.raises(feedback.MotorFeedbackError):
        feedback.check_temperatures({'shoulder_lift': 6533.6, 'elbow_flex': 70.0})
    with pytest.raises(feedback.MotorFeedbackError):
        feedback.check_temperatures({'shoulder_lift': 6533.6})
