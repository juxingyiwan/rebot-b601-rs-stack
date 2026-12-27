"""Installed follower methods, fake motors, and kernel-denied hardware I/O."""
from copy import deepcopy
from types import SimpleNamespace as NS
import math
import threading

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_control import plant


def native_plant():
    native = pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.native_manual import NativeManualSender
    robot, state = plant()
    robot.config = native.SeeedB601RSFollowerConfig(port='can0',cameras={})
    robot.is_connected = True
    robot.motor_type = 'rs'
    robot.bus = NS(poll_feedback_once=lambda: None)
    robot._check_motor_temperatures = lambda *a, **k: None
    robot.sft_home.send = lambda operation, action: operation(action)
    for motor in robot.motors.values():
        motor.request_feedback = lambda: None
    return robot, state, NativeManualSender(robot)


def prepare(sender, q=None, **overrides):
    args = dict(kp=[0.]*6, kd=[3.,5.,5.,3.,4.,4.], gravity=[1.]*6,
                gripper_kp=0., gripper_kd=0., gripper_feedforward_limit=1.)
    args.update(overrides)
    sender.prepare([0.]*7 if q is None else q, **args)


def test_real_native_sender_uses_motor_kd_and_no_sdk_velocity_in_host_torque():
    robot, state, sender = native_plant()
    before = deepcopy(vars(robot.config))
    state['physical'][:] = [1.,2.,3.,4.,5.,6.,60.]
    for i,motor in enumerate(robot.motors.values()):
        motor.get_state = lambda i=i: NS(pos=math.radians(state['physical'][i]), vel=999.)
    prepare(sender,state['physical'])
    assert not state['calls']
    sender.send()
    assert len(state['calls']) == 7
    for i,(_,packet) in enumerate(state['calls'][:6]):
        assert packet == pytest.approx((math.radians(state['physical'][i]),0.,0.,[3,5,5,3,4,4][i],1.))
    assert state['calls'][-1][1] == (0,0,0,1.5,0.)
    assert vars(robot.config) == before and robot.config.gravity_compensation is False


@pytest.mark.parametrize('failure',['missing_gripper','nonfinite_gripper','bad_gravity','bad_damping','worker','blocked'])
def test_invalid_native_preparation_sends_no_partial_motor_commands(failure):
    robot,state,sender=native_plant()
    if failure=='missing_gripper':robot.motors['gripper'].get_state=lambda:None
    if failure=='nonfinite_gripper':robot.motors['gripper'].get_state=lambda:NS(pos=math.nan,vel=0.)
    if failure=='blocked':robot.sft_home.policy_blocked=True
    kwargs = {'gravity':[math.nan]*6} if failure=='bad_gravity' else {'kd':[0.]*6} if failure=='bad_damping' else {}
    if failure=='worker':
        errors=[]
        def work():
            try:prepare(sender)
            except CommandRejected as exc:errors.append(exc)
        worker=threading.Thread(target=work);worker.start();worker.join()
        assert errors
    else:
        with pytest.raises((CommandRejected,ValueError)):prepare(sender,**kwargs)
    assert not state['calls']


@pytest.mark.parametrize('failure',['motor','temperature'])
def test_native_exception_cannot_leak_manual_configuration_into_cleanup(failure):
    robot,state,sender=native_plant()
    before=deepcopy(vars(robot.config))
    def fail(*a,**k):raise RuntimeError('synthetic native failure')
    if failure=='motor':robot.motors[JOINTS[2]].send_mit=fail
    else:robot._check_motor_temperatures=fail
    prepare(sender)
    with pytest.raises(RuntimeError,match='synthetic native failure'):sender.send()
    assert vars(robot.config)==before
    assert robot.config.gravity_compensation is False
    with pytest.raises(CommandRejected,match='complete validation'):sender.send()


def test_nested_release_observes_real_position_configuration_not_manual_view():
    robot,state,sender=native_plant()
    seen=[]
    def nested_release(*args):
        seen.append((robot.config.gravity_compensation,robot.config.mit_kp.copy()))
        robot.sft_home.closed=True
        raise CommandRejected('nested release requested')
    robot.motors[JOINTS[0]].send_mit=nested_release
    prepare(sender)
    with pytest.raises(CommandRejected,match='nested release'):sender.send()
    assert seen==[(False,robot.config.mit_kp)]
    assert state['calls']==[]


def test_reference_approval_does_not_implicitly_approve_native_total_torque(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import manual,gravity_reference
    model=tmp_path/'model';model.write_bytes(b'model')
    monkeypatch.setattr(gravity_reference,'load_gravity_reference',lambda *a,**k:object())
    import hashlib
    trial=dict(urdf_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),native_total_torque_bound_verified=False)
    with pytest.raises(ValueError,match='total torque'):
        manual.verify_model(NS(gravity_urdf_path=model,gravity_compensation=False),trial)


def test_reset_discards_prepared_command_and_native_gripper_history():
    robot,state,sender=native_plant()
    prepare(sender)
    assert sender._prepared is not None
    sender.reset()
    assert sender._prepared is None
    assert not hasattr(sender,'_gripper_prev_target_pos')
    with pytest.raises(CommandRejected,match='complete validation'):sender.send()
    assert state['calls']==[]
