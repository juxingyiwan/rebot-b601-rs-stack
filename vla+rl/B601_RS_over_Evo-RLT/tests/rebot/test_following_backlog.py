"""Reproduce follower backlog without raising the native tracking trip."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.dual_control import DualRebotControl
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from evo_rlt.adapters.lerobot.rebot.position_probe import sample_check
from evo_rlt.adapters.lerobot.rebot.clearance_probe import CLEARANCE_TRACKING_ERROR_DEG,plan


def planner():
    c=DualRebotControl(NS(),max_speed_deg_s=40.)
    c.limits=np.array([[-180.,270.]]*7);c.last_target=np.zeros(7);c.last_update=1.
    return c


def test_follower_lag_cannot_accumulate_an_unreachable_next_command():
    c=planner();c.last_target[2]=7.932386875
    measured=np.zeros(7);measured[2]=3.230066538
    requested=np.zeros(7);requested[2]=9.009046555
    limited=c._manual_following_target(requested,measured,1.05)
    assert requested[2]-measured[2]>5.
    assert limited[2]==pytest.approx(measured[2]+4.)
    assert abs(limited[2]-c.last_target[2])<=2.
    # The master input is preserved; only the follower's executable goal changes.
    assert requested[2]==pytest.approx(9.009046555)


def test_velocity_and_joint_bounds_still_apply_when_tracking_margin_is_available():
    c=planner();measured=np.zeros(7);desired=np.full(7,100.)
    assert np.max(c._manual_following_target(desired,measured,20.))<=2.
    c.limits[0]=[-.1,.1]
    assert c._manual_following_target(desired,measured,1.05)[0]==.1


def test_incompatible_tracking_and_velocity_envelopes_reject_instead_of_jumping():
    c=planner();c.last_target[2]=20.
    with pytest.raises(CommandRejected,match='No safe intersection'):
        c._manual_following_target(np.full(7,30.),np.zeros(7),1.05)


def test_clearance_elbow_allowance_is_separate_from_general_probe_tracking():
    target=np.array([0.,5.,2.65,0.,0.,0.,0.]);measured=np.array([0.,4.5,.11,0.,0.,0.,0.])
    with pytest.raises(CommandRejected):sample_check(measured,target)
    sample_check(measured,target,tracking_error_deg=CLEARANCE_TRACKING_ERROR_DEG)
    measured[2]=-.851
    with pytest.raises(CommandRejected):sample_check(measured,target,tracking_error_deg=CLEARANCE_TRACKING_ERROR_DEG)
    assert plan()['pd_position_and_damping_bound_nm'][2]<9.52


def test_clearance_still_keeps_other_axis_guards_and_zero_feedforward():
    q=np.zeros(7);q[4]=2.001
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7),tracking_error_deg=CLEARANCE_TRACKING_ERROR_DEG)
    assert not plan()['compensation_applied']


def test_clearance_allows_observed_wrist_settling_without_changing_arm_speed_or_effort_bound():
    from evo_rlt.adapters.lerobot.rebot.clearance_probe import plan,CLEARANCE_SPEED_DEG_S
    limits=plan()['stop']['encoder_speed_deg_s']
    assert limits==[2.,2.,2.,2.,3.,2.]
    assert plan()['pd_position_and_damping_bound_nm'][4]<1.96
    assert CLEARANCE_SPEED_DEG_S[1:3]==(2.,2.)


def test_clearance_wrist_pd_load_margin_does_not_relax_general_probe_or_home():
    q=np.zeros(7);q[3]=-2.3
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7))
    sample_check(q,np.zeros(7),tracking_error_deg=CLEARANCE_TRACKING_ERROR_DEG)
    assert plan()['pd_position_and_damping_bound_nm'][3]<2.80
    q[3]=-3.001
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7),tracking_error_deg=CLEARANCE_TRACKING_ERROR_DEG)
