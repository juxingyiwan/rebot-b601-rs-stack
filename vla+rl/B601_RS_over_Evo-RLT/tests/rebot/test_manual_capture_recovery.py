"""Regression for the 2026-11-22 speed-stop -> capture drift -> torque-off bug.

Exercise the actual session loop, encoder estimator, capture and mailbox using
fake feedback/sends. This is fault-path coverage, not a robot dynamics model.
"""
from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import manual_session as session
from evo_rlt.adapters.lerobot.rebot import manual_control as ctl
from evo_rlt.adapters.lerobot.rebot import official_basic, native_manual, load_hold, reference_dose
from evo_rlt.adapters.lerobot.rebot.feedback import MotorFeedbackError, check_temperatures
from .test_lifecycle import fixture_robot


@pytest.mark.parametrize('trigger', ['speed', 'capture_check', 'return_hold'])
@pytest.mark.parametrize('ending', ['home', 'temperature', 'can'])
def test_capture_excursion_keeps_owner_until_ack_or_real_fault(monkeypatch, tmp_path, trigger, ending):
    clock = [0.]
    state = dict(phase='approach', phase_start=0., motion_start=None, homes=0, drift=False)
    monkeypatch.setattr(session.time, 'monotonic', lambda: clock[0])
    def sleep(dt):
        clock[0] += .04
        assert clock[0] < 130., 'session did not reach the expected terminal condition'
    monkeypatch.setattr(session.time, 'sleep', sleep)
    monkeypatch.setattr(session, 'homing_deadline', lambda seconds: nullcontext())
    base = np.array([1., 5., 14., -3., -3., 0., 0.])
    monkeypatch.setattr(load_hold, 'load_plan', lambda **kw: dict(reference=base, source='fake'))
    monkeypatch.setattr(reference_dose, 'recipe', lambda age: (base.copy(),))
    monkeypatch.setattr(official_basic, 'plan', lambda **kw: {})
    robot, calls = fixture_robot(camera_connected=False)
    robot.config = NS(port='fake', joint_limits={j: (-145., 200.) for j in session.JOINTS},
                      gripper_mit_kp=12., gripper_mit_kd=.05, gripper_mit_torque_limit=3.5)
    scope = NS(stage='official-free', gravity=lambda q: np.zeros(6), pending=None)
    scope.authorize_official_frame = lambda *args: None
    robot._compensation_probe = scope
    def feedback():
        assert 'disable' not in calls and 'home_requested' not in calls
        q = base.copy()
        if state['motion_start'] is not None:
            q[0] -= min(10., max(0., clock[0]-state['motion_start'])*25.)
        if state['drift'] and clock[0]-state['phase_start'] >= 4.:
            if ending == 'temperature':
                check_temperatures({'elbow_flex': 70.})
            if ending == 'can':
                raise MotorFeedbackError('injected CAN loss')
        return q, {'temperature_max': 54.}
    robot.sft_home.monitor = NS(refresh_disabled=feedback, close=lambda: None)
    frames = []
    class Sender:
        def __init__(self, robot): pass
        def prepare(self, target, **kw): self.next = (clock[0], state['phase'], target.copy(), kw)
        def send(self):
            assert robot.sft_home.ready and not robot.sft_home.closed
            frames.append(self.next)
        def reset(self): pass
    class Wire:
        def __init__(self, *args, **kw): self.seen=set(range(1,8)); self.peak_ff={}; self.last={}
        def check(self): pass
        def close(self): pass
    monkeypatch.setattr(native_manual, 'NativeManualSender', Sender)
    monkeypatch.setattr(official_basic, 'OfficialWireAudit', Wire)
    events = []
    def emit(event, **data):
        events.append((event, data))
        if event == 'manual_phase':
            state.update(phase=data['phase'], phase_start=clock[0])
            wanted = {'speed': 'free_guidance', 'capture_check': 'capture_check', 'return_hold': 'return_hold'}[trigger]
            if state['motion_start'] is None and data['phase'] == wanted:
                state['motion_start'] = clock[0]+.2
        if event == 'capture_excursion_latched': state['drift'] = True
    original_poll = ctl.OperatorMailbox.poll
    def poll(box, allowed):
        if box.phase == 'ready_free': ctl.operator_command(tmp_path, 'push')
        if trigger == 'return_hold' and box.phase == 'free_guidance' and state['homes'] == 0:
            ctl.operator_command(tmp_path, 'home'); state['homes'] += 1
        if box.phase == 'fault_hold':
            assert allowed == ['home']
            assert 'disable' not in calls and 'home_requested' not in calls
            if ending == 'home' and state['drift'] and clock[0]-state['phase_start'] >= 8.:
                ctl.operator_command(tmp_path, 'home'); state['homes'] += 1
        return original_poll(box, allowed)
    monkeypatch.setattr(ctl.OperatorMailbox, 'poll', poll)
    kwargs = dict(previous_calibration=(np.ones(6), {str(i): dict(friction_nm=.2) for i in (2,3,4)}), free=True)
    if ending == 'home':
        rows, result, _ = session.run(robot, emit, tmp_path, **kwargs)
        assert result['fault'] and result['passed'] is None
        if trigger == 'speed': assert 'speed guard' in result['fault']
        if trigger == 'capture_check': assert not result['capture_verified']
        assert sum(e == 'operator_authorized_home_ready' for e, _ in events) == 1
        assert state['homes'] == (2 if trigger == 'return_hold' else 1)
        assert not hasattr(robot, '_native_home_inhibited')
        # Normal lifecycle only runs after the fresh operator acknowledgement.
        robot.sft_home.monitor = NS(refresh_disabled=lambda: (np.zeros(7), {}), close=lambda: None)
        robot.disconnect()
        assert calls.index('home_verified') < calls.index('disable')
    else:
        with pytest.raises(MotorFeedbackError, match='temperature|CAN loss'):
            session.run(robot, emit, tmp_path, **kwargs)
        assert 'Manual feedback fault' in robot._native_home_inhibited
        assert not any(e == 'operator_authorized_home_ready' for e, _ in events)
    assert state['drift']
    assert sum(e == 'capture_excursion_latched' for e, _ in events) == 1
    held = [x for x in frames if x[1] == 'fault_hold']
    assert held[-1][0]-held[0][0] > 3.5
    # After ramp completion the target stays latched; it must not silently
    # recapture the moving hand or return to free FOLLOW after a stop.
    assert np.allclose(held[-1][2], held[-2][2])
