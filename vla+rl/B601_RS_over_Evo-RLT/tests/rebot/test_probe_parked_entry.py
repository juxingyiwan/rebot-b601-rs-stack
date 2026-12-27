import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot.position_probe import parked_pose_check, sample_check, PositionProbeScope, preflight_pose
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_position_probe import body


def test_parked_admission_and_active_tracking_have_separate_two_degree_checks():
    q=np.zeros(7);q[4]=-1.97
    np.testing.assert_equal(parked_pose_check(q),q)
    robot=body();scope=PositionProbeScope(robot,'leader')
    scope.check_startup_pose(q)
    sample_check(q,np.zeros(7))
    q[1]=1.97
    sample_check(q,np.zeros(7))
    q[1]=2.001
    with pytest.raises(CommandRejected,match='tracking envelope'):sample_check(q,np.zeros(7))


@pytest.mark.parametrize('axis,value',[(0,2.001),(4,-2.001),(6,.501),(2,float('nan'))])
def test_invalid_parked_pose_rejected(axis,value):
    q=np.zeros(7);q[axis]=value
    with pytest.raises(CommandRejected):parked_pose_check(q)


def test_health_and_disabled_gates_remain_mandatory():
    values={i:dict(position_deg=(-1.97 if i==5 else 0.),mode=0,flags=0) for i in range(1,8)}
    report=dict(blockers=[],samples=[values]);preflight_pose({'leader':report})
    values[1]['mode']=1
    with pytest.raises(CommandRejected):preflight_pose({'leader':report})
    values[1]['mode']=0;report['blockers']=['identity mismatch']
    with pytest.raises(CommandRejected):preflight_pose({'leader':report})


def test_clearance_disabled_wrist_settling_is_admitted_only_before_native_home():
    from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope
    from types import SimpleNamespace
    q=np.zeros(7);q[4]=-6.471046005951014
    scope=SimpleNamespace(stage='clearance')
    np.testing.assert_equal(CompensationProbeScope.check_startup_pose(scope,q),q)
    with pytest.raises(CommandRejected):parked_pose_check(q)
    # Admitting an unpowered wrist does not relax its active two-degree trip.
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7))
    q[4]=-10.001
    with pytest.raises(CommandRejected):CompensationProbeScope.check_startup_pose(scope,q)
    q[4]=-6.;q[1]=2.001
    with pytest.raises(CommandRejected):CompensationProbeScope.check_startup_pose(scope,q)
