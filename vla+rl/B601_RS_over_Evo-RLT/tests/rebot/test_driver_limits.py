"""Both roles use one follower baseline, including raw native and home sends."""
import copy,math,threading
import numpy as np
from types import SimpleNamespace as NS
import pytest
from evo_rlt.adapters.lerobot.rebot import driver_limits as m,registered_arm,feedback
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,ReleaseGuard,make_follower
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS


def test_real_configs_are_identical_for_ranges_temperature_and_torque():
    lerobot_b601 = pytest.importorskip('lerobot_robot_seeed_b601')
    SeeedB601RSFollowerConfig = lerobot_b601.SeeedB601RSFollowerConfig
    if not (m.PROJECT_ROOT / 'configs/hardware/dual_rebot_identity.json').is_file():
        pytest.skip('Lab-local dual_rebot_identity.json not present in public overlay checkout')
    p=m.load();configs=[]
    for role in ('follower','leader'):
        a=registered_arm.registration(role)
        c=SeeedB601RSFollowerConfig(id=a['robot_id'],port=a['interface'],calibration_dir=a['calibration'].parent,cameras={})
        registered_arm.apply_registered_limits(c,role);configs.append(c)
        r=make_follower(c,lambda *a,**k:None,lock_owned=True,registered_role=role,operation='home')
        assert r.bus is None and r._driver_limit_policy==p
    for field in ('joint_limits','temp_alarm_threshold_c','temp_overheat_threshold_c','temp_emergency_disable_threshold_c','gripper_mit_torque_limit','gripper_mit_hold_torque_limit'):
        assert getattr(configs[0],field)==getattr(configs[1],field)
    assert configs[0].joint_limits['shoulder_lift']==(-1,170)
    assert configs[0].joint_limits['elbow_flex']==(-1,200)
    assert configs[0].joint_limits['gripper']==(-1,270)
    assert feedback.TEMPERATURE_LIMIT_C==p['temperature_limit_c']==70
    assert p['automatic_home_temperature_c']==65
    assert configs[0].temp_overheat_threshold_c==configs[0].temp_emergency_disable_threshold_c==70


@pytest.mark.parametrize('role',['leader','follower'])
@pytest.mark.parametrize('home',[False,True])
def test_packet_guard_includes_native_p_d_and_feedforward_in_both_roles(role,home):
    p=m.load();calls=[];state=NS(pos=0.,vel=0.)
    r=NS(_driver_limit_policy=p,_sft_homing=home)
    life=NS(robot=r,owner=threading.get_ident(),enable_authorized=False,send=lambda fn,a:fn(a))
    motor=ReleaseGuard(NS(get_state=lambda:state,send_mit=lambda *a:calls.append(a)),life,JOINTS[1])
    motor.send_mit(.1,0.,150.,10.,1.)
    assert len(calls)==1
    # Each case would fit a feedforward-only check; P or D makes total exceed 36.
    for args in ((.3,0.,150.,10.,0.),(0.,4.,150.,10.,0.),(.1,0.,150.,10.,22.)):
        with pytest.raises(CommandRejected,match=r'P\+D\+FF'):motor.send_mit(*args)
    assert len(calls)==1
    state.pos=float('nan')
    with pytest.raises(CommandRejected):motor.send_mit(0.,0.,150.,10.,0.)
    assert len(calls)==1


def test_native_readbacks_must_match_all_seven_and_never_write(monkeypatch):
    p=m.load();actual={j:dict(limit_torque=p['firmware_limit_torque_nm'][j],limit_cur=p['firmware_limit_cur_a'][j]) for j in JOINTS}
    monkeypatch.setattr(m,'read_parameters',lambda _:copy.deepcopy(actual))
    assert m.verify_live(NS(port='can0'))==m.verify_live(NS(port='can1'))
    actual[JOINTS[2]]['limit_cur']=50
    with pytest.raises(RuntimeError,match='baseline'):m.verify_live(NS(port='can1'))
    del actual[JOINTS[2]]
    with pytest.raises(RuntimeError,match='Incomplete'):m.verify_live(NS(port='can0'))


def test_old_private_angle_overrides_cannot_be_silently_reintroduced():
    with pytest.raises(RuntimeError):registered_arm.joint_limits(dict(role='leader',joint_lower_limits_deg={'gripper':-2.}))
    assert registered_arm.joint_limits(dict(role='leader'))==registered_arm.joint_limits(dict(role='follower'))


def test_only_encoder_half_step_is_normalized_at_a_physical_boundary():
    limits=np.array([[0.,1.]]*7);half=m.ENCODER_POSITION_HALF_STEP_DEG
    measured=np.array([-half,1.+half]+[.5]*5)
    normalized=m.normalize_measured_boundary(measured,limits)
    np.testing.assert_allclose(normalized[:2],[0.,1.])
    farther=measured.copy();farther[0]=-half-1e-4
    assert m.normalize_measured_boundary(farther,limits)[0]<0.
