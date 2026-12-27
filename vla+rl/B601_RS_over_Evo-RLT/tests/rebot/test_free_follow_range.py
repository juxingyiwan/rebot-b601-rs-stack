import numpy as np
import pytest
from types import SimpleNamespace as NS
from evo_rlt.adapters.lerobot.rebot import handoff_probe as p
from evo_rlt.adapters.lerobot.rebot.following_analysis import fit_response
from tests.rebot.test_handoff_probe import scoped_runtime


@pytest.mark.parametrize('role',['leader','follower'])
def test_free_scope_uses_real_limits_and_retains_gripper_and_packet_guards(monkeypatch,role):
    rt,state,clock=scoped_runtime(monkeypatch,role)
    scope=p.HandoffScope(rt.robot,role);gripper=scope.bounds[6].copy()
    scope.bind(hand_guidance=True,start_at_zero=True,free_range=True)
    actual=np.array([rt.robot.config.joint_limits[j] for j in p.JOINTS[:6]])
    assert np.array_equal(scope.bounds[:6],actual) and np.array_equal(scope.bounds[6],gripper)
    q=np.zeros(7);q[0]=actual[0,1]+1
    with pytest.raises(p.CommandRejected):scope.position(q)
    q[:]=0;q[6]=20
    with pytest.raises(p.CommandRejected):scope.position(q)


def test_free_guard_accepts_large_motion_but_preserves_common_limits_and_gripper():
    base={r:[0.]*7 for r in ('leader','follower')}
    c=NS(manual_input_offset=np.zeros(7),last_target=np.zeros(7),limits=np.array([[-90,90]]*7))
    s={'leader':{'physical':[30.,20.,40.,20.,10.,20.,0.]}}
    assert p.hand_follow_guard(base,s,c,free_range=True) is None
    assert p.hand_follow_guard(base,s,c) is not None
    s['leader']['physical'][0]=91
    assert 'joint limit' in p.hand_follow_guard(base,s,c,free_range=True)
    s['leader']['physical'][0]=0;s['leader']['physical'][6]=1
    assert 'Gripper' in p.hand_follow_guard(base,s,c,free_range=True)


@pytest.mark.parametrize('kwargs',[{},dict(hand_guidance=True),dict(hand_guidance=True,start_at_zero=True,elbow_excursion=12)])
def test_free_range_requires_explicit_compatible_entry(kwargs):
    with pytest.raises(ValueError):p.plan(free_range=True,**kwargs)


@pytest.mark.parametrize('gain,bias,label',[(1,-2,'fixed_dominant'),(.7,0,'proportional_dominant'),(.7,-2,'mixed'),(1,0,'negligible')])
def test_offset_and_ratio_are_distinguished_with_held_out_levels(gain,bias,label):
    x=np.array([5.,10.,15.,20.,25.])
    assert fit_response(x,gain*x+bias)['classification']==label


def test_single_pose_or_small_span_cannot_identify_error_model():
    assert fit_response([2.83],[.88])['classification']=='insufficient'
    assert fit_response([1.,2.,3.,4.],[0.,0.,1.,2.])['classification']=='insufficient'
