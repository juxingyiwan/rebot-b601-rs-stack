import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.position_probe import sample_check
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected

@pytest.mark.parametrize('value',[-1.010785,-1.049,1.049])
def test_zero_target_wrist_within_two_degree_tracking_margin(value):
    q=np.zeros(7);q[4]=value
    sample_check(q,np.zeros(7))

@pytest.mark.parametrize('axis,value',[(4,-2.001),(4,2.001),(0,2.001),(1,2.001),(2,2.001),(3,2.001),(5,2.001),(6,.501)])
def test_other_bounds_stay_strict(axis,value):
    q=np.zeros(7);q[axis]=value
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7))

def test_moving_wrist_uses_target_relative_two_degree_bound():
    q=np.zeros(7);target=np.zeros(7);target[4]=1.;q[4]=3.001
    with pytest.raises(CommandRejected):sample_check(q,target)

def test_motion_jump_still_rejected():
    q=np.zeros(7);q[4]=-1.04;previous=q.copy();previous[4]=-.4
    with pytest.raises(CommandRejected,match='rapidly'):sample_check(q,np.zeros(7),previous)
