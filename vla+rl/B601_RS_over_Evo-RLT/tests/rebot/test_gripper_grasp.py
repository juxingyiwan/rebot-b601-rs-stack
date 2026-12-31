"""Follower-only supported grasp: contact hypothesis, release and native cap."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

_script = Path(__file__).resolve().parents[2]/'scripts/hardware/probe_gripper_grasp.py'
if not _script.is_file():
    pytest.skip('lab-only scripts/hardware/probe_gripper_grasp.py absent', allow_module_level=True)
spec=importlib.util.spec_from_file_location('supported_grasp', _script)
grasp=importlib.util.module_from_spec(spec);spec.loader.exec_module(grasp)


def simulate(contact,placement_delay=0.):
    p=grasp.Program();q=np.zeros(7);records=[]
    placement_ready=None
    for n in range(6000):
        phase=p.phase
        if phase=='await_object' and placement_ready is None:placement_ready=n*.02
        cmd='clear' if phase=='await_object' and n*.02-placement_ready>=placement_delay else ('home' if phase=='await_removal' else None)
        target=p.update(n*.02,q,cmd)
        records.append((n*.02,p.phase,target.copy(),q.copy()))
        change=np.clip((target[6]-q[6])*.8,-.16,.16)
        q[6]+=change
        if contact and p.phase in ('closing','holding'):q[6]=max(40.,q[6])
        if p.finished:break
    return p,records


def test_supported_contact_hold_release_completes_before_home():
    p,rows=simulate(True)
    assert p.finished and p.contact_detected and p.error is None
    held=[r for r in rows if r[1]=='holding']
    assert held[-1][0]-held[0][0]>=9.9 and p.hold_drift<.1
    assert rows[-1][3][6]>119. and rows[-1][2][6]==120.
    assert all(np.array_equal(r[2][:6],np.zeros(6)) for r in rows)
    assert max(abs(r[2][6]-r[3][6]) for r in rows)<4.01


def test_no_object_cannot_pass_contact_gate_and_still_releases():
    p,rows=simulate(False)
    assert p.finished and not p.contact_detected
    assert p.error=='No supported-object contact detected'
    assert rows[-1][2][6]==120.


def test_placement_wait_never_closes_before_hands_clear_ack():
    p=grasp.Program();p.phase='await_object';p.target[6]=120.
    q=np.zeros(7);q[6]=120.
    for n in range(100):assert p.update(n*.02,q)[6]==120.
    assert not p.placed
    assert p.update(2.,q,'clear')[6]<120. and p.placed


def test_pretrip_during_placement_never_closes_or_accepts_stale_clear():
    p=grasp.Program();p.phase='await_object';p.target[6]=120.;q=np.zeros(7);q[6]=120.
    assert p.update(0.,q,temperature=65.)[6]==120.
    assert p.update(.02,q,'clear',temperature=65.)[6]==120. and not p.placed
    assert p.error


def test_release_completion_requires_actual_open_command_not_just_feedback():
    p=grasp.Program();p.phase='reopening';p.target[6]=116.;p.quiet_since=0.;q=np.zeros(7);q[6]=120.
    p.update(10.,q)
    assert not p.finished and p.target[6]<120.


@pytest.mark.parametrize('q',[[0.]*6,[float('nan')]*7,[4.]+[0.]*6,[0.]*6+[271.]])
def test_invalid_or_moved_arm_feedback_is_not_a_grasp(q):
    with pytest.raises(grasp.CommandRejected):grasp.Program().update(0.,q)


def test_stale_feedback_is_rejected():
    p=grasp.Program();p.update(0.,np.zeros(7))
    with pytest.raises(grasp.CommandRejected):p.update(.2,np.zeros(7))


def test_operator_abort_waits_for_clear_confirmation_then_releases():
    p=grasp.Program();p.phase='await_object';p.target[6]=120.;q=np.zeros(7);q[6]=120.
    p.update(0.,q,'home');p.update(.1,q);p.update(.2,q);p.update(.3,q);p.update(.4,q);p.update(.5,q)
    assert p.finished and p.error


def test_installed_native_sender_enforces_one_nm_active_cap_without_changing_real_config():
    from tests.rebot.test_native_manual import native_plant,prepare
    robot,state,sender=native_plant();sender.config.gripper_mit_torque_limit=1.;sender.config.gripper_mit_hold_torque_limit=1.
    for m in robot.motors.values():m.get_state=lambda:type('S',(),{'pos':0.,'vel':-20.})()
    prepare(sender,q=np.array([0.]*6+[10.]),gripper_kp=12.,gripper_kd=.05,gripper_feedforward_limit=1.)
    sender.send()
    assert state['calls'][-1][1][-1]<=1.
    assert robot.config.gripper_mit_torque_limit==3.5


def test_supported_object_release_cannot_start_homing_before_removal_confirmation():
    p=grasp.Program();p.placed=True;p.phase='reopening';p.target[6]=120.;q=np.zeros(7);q[6]=120.
    for n in range(100):p.update(n*.02,q)
    assert p.phase=='await_removal' and not p.finished
    assert p.update(2.,q,'home')[6]==120. and p.finished and p.removal_confirmed


def test_seventy_second_placement_wait_does_not_consume_active_test_window():
    p,rows=simulate(True,placement_delay=70.)
    assert p.finished and p.contact_detected and p.error is None
    assert rows[-1][0]-p.active_started<45.


def test_placement_timeout_never_accepts_late_clear_or_closes():
    p=grasp.Program();p.phase='await_object';p.target[6]=120.;p.started=0.;p.placement_started=0.;p.previous=(89.98,120.)
    q=np.zeros(7);q[6]=120.
    assert p.update(90.,q,'clear')[6]==120.
    assert p.error=='Placement confirmation timeout' and not p.placed


def test_late_clear_requires_enough_remaining_budget_for_whole_cycle():
    p=grasp.Program();p.phase='await_object';p.target[6]=120.;p.started=0.;p.placement_started=30.;p.previous=(105.99,120.)
    q=np.zeros(7);q[6]=120.
    assert p.update(106.,q,'clear')[6]==120.
    assert p.error=='Insufficient time for a complete grasp cycle' and not p.placed


def test_completed_release_waits_for_removal_without_restarting_motion_timer():
    p=grasp.Program();p.phase='await_removal';p.target[6]=120.;p.started=0.;p.active_started=50.;p.previous=(199.98,120.)
    q=np.zeros(7);q[6]=120.
    assert p.update(200.,q)[6]==120. and p.error is None and not p.finished
    assert p.update(200.02,q,'home')[6]==120. and p.finished
