import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.clearance_probe import recipe,validate_target,effect_result,plan
from evo_rlt.adapters.lerobot.rebot.position_probe import sample_check,KP,KD
from evo_rlt.adapters.lerobot.rebot.compensation_probe import recipe as dispatch
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_compensation_probe import candidate


@pytest.mark.parametrize('axis',range(6))
@pytest.mark.parametrize('sign',[-1.,1.])
@pytest.mark.parametrize('target_angle',[0.,5.])
def test_all_arm_axes_allow_two_degree_tracking_error_and_trip_above(axis,sign,target_angle):
    target=np.zeros(7);target[axis]=target_angle
    q=target.copy();q[axis]+=sign*2.
    sample_check(q,target)
    q[axis]+=sign*.001
    with pytest.raises(CommandRejected,match='tracking envelope'):
        sample_check(q,target)


def test_relaxed_tracking_keeps_gripper_and_per_frame_guards():
    q=np.zeros(7);q[1]=2.;previous=q.copy();previous[1]=1.5
    sample_check(q,np.zeros(7),previous)
    previous[1]=1.499
    with pytest.raises(CommandRejected,match='changed too rapidly'):
        sample_check(q,np.zeros(7),previous)
    q=np.zeros(7);q[6]=.5;sample_check(q,np.zeros(7))
    q[6]=.501
    with pytest.raises(CommandRejected,match='tracking envelope'):
        sample_check(q,np.zeros(7))


def test_clearance_recipe_is_bounded_slow_and_zero_feedforward():
    rows=[]
    for t in np.linspace(0,130,13001):
        q,axis,fraction,phase=dispatch(float(t),'clearance');validate_target(q);rows.append(q)
        assert axis is None and fraction==0
    assert np.max(np.abs(np.diff(rows,axis=0))/.01)<.4
    assert np.array_equal(rows[-1],np.zeros(7))
    assert np.array_equal(recipe(75)[0],[0,5,5,0,0,0,0])
    assert not plan()['clearance_verified']


def test_clearance_scope_keeps_native_gains_and_rejects_added_torque():
    r,s=candidate();s.stage='clearance'
    q,ff,*_=s.prepare_frame(75,[0.]*7)
    assert s.duration==130 and np.all(ff==0) and np.all(s.ff_caps==0)
    s.validate_target(q);s.validate_prepared(q,KP,KD,ff,0.)
    with pytest.raises(CommandRejected):s.validate_prepared(q,KP,KD,np.ones(6)*.01,0.)
    with pytest.raises(CommandRejected):validate_target(np.array([0,5.01,5.01,0,0,0,0]))
    assert not effect_result([])['position_response']['passed']


def test_shoulder_precedes_elbow_and_reverse_order_on_return():
    assert np.array_equal(recipe(34)[0],[0,5,0,0,0,0,0])
    assert np.array_equal(recipe(38)[0],[0,5,0,0,0,0,0])
    assert 0 < recipe(53)[0][2] < 5 and recipe(53)[0][1]==5
    assert recipe(98)[0][1]==5 and 0<recipe(98)[0][2]<5
    assert recipe(118)[0][2]==0 and 0<recipe(118)[0][1]<5
    with pytest.raises(CommandRejected):validate_target(np.array([0,2,2,0,0,0,0]))
