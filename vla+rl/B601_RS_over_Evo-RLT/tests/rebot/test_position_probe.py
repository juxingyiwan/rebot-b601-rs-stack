"""Commissioning admission, actual native sender and original cleanup contracts."""
from contextlib import nullcontext
import math
from threading import Event
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected, HomingLifecycle, ReleaseGuard
from evo_rlt.adapters.lerobot.rebot.position_probe import (
    KP, KD, SCALE, PositionProbeScope, recipe, run_probe, sample_check, preflight_pose,
)


def config():
    return NS(gravity_compensation=False, joint_directions=dict(zip(JOINTS,SCALE)),
        mit_kp=dict(zip(JOINTS[:6],KP)), mit_kd=dict(zip(JOINTS[:6],KD)),
        gripper_mit_kp=12., gripper_mit_kd=.05, gripper_mit_torque_limit=3.5,
        joint_limits={j:(-5.,270.) for j in JOINTS}, cameras={})


def action(q):
    return {j+'.pos':float(v)/s for j,v,s in zip(JOINTS,q,SCALE)}


def body():
    r=NS(config=config())
    r.sft_home=HomingLifecycle(r,lambda *a,**k:None)
    r.sft_home.ready=True
    r._position_probe=PositionProbeScope(r,'leader')
    return r


def test_fixed_recipe_is_slow_small_and_never_moves_follower_or_two_axes():
    qs=np.asarray([recipe(t,'leader') for t in np.linspace(0,22,22001)])
    assert qs.min()>=0 and qs.max()<=.5
    assert np.all(qs[:,[0,3,4,5,6]]==0)
    assert not np.any((qs[:,1]>0)&(qs[:,2]>0))
    assert np.max(np.abs(np.diff(qs,axis=0))/.001)<.197
    assert recipe(7,'leader')[1]==.5 and recipe(15,'leader')[2]==.5
    assert np.array_equal(recipe(22,'leader'),np.zeros(7))
    assert all(np.array_equal(recipe(t,'follower'),np.zeros(7)) for t in range(23))


@pytest.mark.parametrize('q',[
    [0,.500001,0,0,0,0,0], [0,-.0001,0,0,0,0,0],
    [0,.2,.2,0,0,0,0], [.001,0,0,0,0,0,0],
    [0,0,0,.001,0,0,0], [0,0,0,0,0,0,.001],
    [0,float('nan'),0,0,0,0,0],
])
def test_targets_rejected_before_any_sender_is_called(q):
    r=body()
    with pytest.raises(CommandRejected):
        r.sft_home.send(lambda _:pytest.fail('invalid action reached sender'),action(q))
    assert r._position_probe.current is None


def test_follower_scope_cannot_move_even_half_a_degree():
    r=body();r._position_probe=PositionProbeScope(r,'follower')
    with pytest.raises(CommandRejected):
        with r._position_probe.command(action([0,.1,0,0,0,0,0])):pass


def test_raw_mit_and_parameter_writes_cannot_escape_probe_scope():
    r=body();sent=[]
    inner=NS(send_mit=lambda *a:sent.append(a),
             set_can_timeout_ms=lambda *a:pytest.fail('register write escaped'),
             robstride_set_param_f32=lambda *a:pytest.fail('register write escaped'),
             robstride_set_active_report=lambda v:sent.append(('report',v)))
    motor=ReleaseGuard(inner,r.sft_home,JOINTS[1])
    with pytest.raises(CommandRejected):motor.send_mit(0.,0.,150.,10.,0.)
    with pytest.raises(CommandRejected):motor.set_can_timeout_ms(1000)
    with pytest.raises(CommandRejected):motor.robstride_set_param_f32(0x700b,1.)
    motor.robstride_set_active_report(True)
    target=action([0,.5,0,0,0,0,0])
    r.sft_home.send(lambda _:motor.send_mit(math.radians(.5),0.,150.,10.,0.),target)
    assert len(sent)==2
    for values in [(0.,0.,0.,10.,0.),(math.radians(.5),0.,150.,10.,1.),
                   (math.radians(.5),1.,150.,10.,0.)]:
        with pytest.raises(CommandRejected):
            r.sft_home.send(lambda _,v=values:motor.send_mit(*v),target)
    assert len(sent)==2


def test_scope_clears_pending_action_after_sender_exception_and_preserves_original_home():
    from tests.rebot.test_lifecycle import fixture_robot
    r=body()
    with pytest.raises(RuntimeError,match='injected'):
        r.sft_home.send(lambda _:(_ for _ in ()).throw(RuntimeError('injected')),action([0.]*7))
    assert r._position_probe.current is None
    original,calls=fixture_robot()
    original._position_probe=PositionProbeScope(NS(config=config()),'leader')
    original.disconnect()
    assert calls.index('home:shutdown')<calls.index('home_verified')<calls.index('disable')


def test_modified_config_is_rejected_before_native_send():
    r=body();r.config.gravity_compensation=True
    with pytest.raises(CommandRejected,match='unchanged native'):
        r.sft_home.send(lambda _:pytest.fail('altered config escaped'),action([0.]*7))


def test_runtime_and_manual_factories_reject_restricted_position_driver():
    from evo_rlt.adapters.lerobot.rebot.dual_control import B601ArmRuntime
    r=body()
    with pytest.raises(CommandRejected,match='position probe'):
        B601ArmRuntime(r,'leader')
    pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.native_manual import NativeManualSender
    with pytest.raises(CommandRejected,match='position probe'):
        NativeManualSender(r)


def test_actual_native_follower_sender_remains_in_position_mode_with_checked_packets():
    driver=pytest.importorskip('lerobot_robot_seeed_b601').SeeedB601RSFollower
    r=body();sent=[]
    r.config.max_relative_target=None
    r.config.pos_vel_velocity=30.
    r.config.temp_alarm_threshold_c=60.
    r.config.temp_overheat_threshold_c=65.
    r.motor_type='rs';r.motor_names=list(JOINTS);r.is_connected=True;r._in_safe_zero=False
    r._check_motor_temperatures=lambda *a,**k:None
    r.mit_output_torque_limit=lambda *a:0.
    r.motors={j:ReleaseGuard(NS(send_mit=lambda *args,j=j:sent.append((j,args))),r.sft_home,j) for j in JOINTS}
    q=[0,.5,0,0,0,0,0]
    result=r.sft_home.send(lambda a:driver.send_action(r,a),action(q))
    assert [result[j+'.pos'] for j in JOINTS]==q and len(sent)==7
    for i,(j,args) in enumerate(sent[:6]):
        assert args==(math.radians(q[i]),0,KP[i],KD[i],0.)
    assert sent[6][1]==(0,0,0,1.5,0.)


def test_feedback_trip_happens_before_the_next_send_and_operator_stop_is_observed():
    clock=NS(t=0.)
    r=body();q=np.zeros(7);events=[];stop=Event();count=[]
    def send(a):
        q[:]=[a[j+'.pos']*s for j,s in zip(JOINTS,SCALE)]
        count.append(1)
        return {j+'.pos':q[i] for i,j in enumerate(JOINTS)}
    r.send_action=lambda a:r.sft_home.send(send,a)
    r.sft_home.feedback=lambda:NS(refresh_disabled=lambda:(q.copy(),{}))
    def sleep(dt):clock.t+=dt
    run_probe(r,'leader',lambda e,**k:events.append(e),stop,clock=lambda:clock.t,
              sleep=sleep,deadline=lambda _:nullcontext())
    assert len(count)>100 and events[-1]=='position_probe_complete'
    stop.set()
    with pytest.raises(CommandRejected,match='stopped'):
        run_probe(r,'leader',lambda *a,**k:None,stop,clock=lambda:clock.t,
                  sleep=sleep,deadline=lambda _:nullcontext())
    old=len(count);stop.clear();q[0]=2.001
    with pytest.raises(CommandRejected,match='near-zero'):
        run_probe(r,'leader',lambda *a,**k:None,stop,clock=lambda:clock.t,
                  sleep=sleep,deadline=lambda _:nullcontext())
    assert len(count)==old


def test_failed_health_or_nonzero_pose_rejects_both_before_owners(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import position_probe as mod,maintenance
    report={r:dict(blockers=[],samples=[{i:dict(position_deg=0.,mode=0,flags=0) for i in range(1,8)}]) for r in ('follower','leader')}
    report['leader']['samples'][0][2]['position_deg']=3.
    monkeypatch.setattr(maintenance,'preflight',lambda:report)
    from evo_rlt.adapters.lerobot.rebot import access,dual_session
    monkeypatch.setattr(access,'require_hardware_available',lambda _:None)
    monkeypatch.setattr(dual_session,'ArmOwner',lambda *a,**k:pytest.fail('owner created before admission'))
    with pytest.raises(CommandRejected,match='near-zero'):mod.execute_probe(tmp_path/'probe')
    assert (tmp_path/'probe/preflight.json').exists()


def test_probe_permission_is_separate_from_runtime_and_home_permission(monkeypatch,tmp_path):
    import json
    from evo_rlt.adapters.lerobot.rebot import access
    f=tmp_path/'configs/hardware/b601_execution_inhibit.json';f.parent.mkdir(parents=True)
    f.write_text(json.dumps(dict(inhibited=True,native_home_maintenance_allowed=True)))
    monkeypatch.setattr(access,'PROJECT_ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='inhibited'):access.require_hardware_available('position_probe')
    f.write_text(json.dumps(dict(inhibited=True,native_home_maintenance_allowed=True,native_position_probe_allowed=True)))
    access.require_hardware_available('position_probe')
    with pytest.raises(RuntimeError,match='inhibited'):access.require_hardware_available('runtime')
    access.require_hardware_available('home')


@pytest.mark.parametrize('operation,wrist_deg,accepted',[
    ('position_probe',3.,False),('position_probe',-1.97,True),('position_probe',-2.01,False),
    ('supported_teleop',-1.44,True),('supported_teleop',-2.65,True),('supported_teleop',-3.01,False),
])
def test_pose_is_rechecked_after_identity_and_lease_before_first_enable(monkeypatch,tmp_path,operation,wrist_deg,accepted):
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    import motorbridge
    from evo_rlt.adapters.lerobot.rebot import registered_arm,disabled_startup,access
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    calls=[]
    monkeypatch.setattr(registered_arm,'apply_registered_limits',lambda *a:None)
    monkeypatch.setattr(registered_arm,'verify_config',lambda *a,**k:dict(interface='can1',calibration_sha256='offline'))
    monkeypatch.setattr(access,'require_hardware_available',lambda *a:None)
    monkeypatch.setattr(disabled_startup,'prepare_disabled_startup',lambda *a:None)
    monkeypatch.setattr(motorbridge,'Controller',lambda **k:NS(close_bus=lambda:None,close=lambda:None))
    from evo_rlt.adapters.lerobot.rebot import supported_teleop
    monkeypatch.setattr(supported_teleop,'load_profile',lambda:{})
    cfg=plugin.SeeedB601RSFollowerConfig(id='probe_offline',port='can1',calibration_dir=tmp_path,cameras={})
    r=make_follower(cfg,lambda *a,**k:None,lock_owned=True,registered_role='leader',operation=operation)
    r.calibration={'offline':True}
    def motors():
        r.motors={j:NS(robstride_get_param_i8=lambda *a:0,
            enable=lambda:calls.append('enable'),close=lambda:None,disable=lambda:calls.append('disable')) for j in JOINTS}
    r._add_motors_to_bus=motors;r._build_gravity_pairing=lambda:None
    r.sft_home.monitor=NS(refresh_disabled=lambda:([0.,0.,0.,0.,wrist_deg,0.,0.],{}),close=lambda:None)
    if accepted:
        monkeypatch.setattr(r,'send_action',lambda a:calls.append('measured_hold'))
        monkeypatch.setattr(r.sft_home,'home',lambda reason:calls.append('home_'+reason))
        r.connect()
        assert calls.count('enable')==7 and calls[0]=='measured_hold'
        assert calls[-1]=='home_startup'
        r.disconnect()
        assert calls.index('home_shutdown')<calls.index('disable')
    else:
        with pytest.raises(CommandRejected):r.connect()
        assert 'enable' not in calls and 'disable' not in calls
    assert r.bus is None and r.sft_home.closed


def test_default_cli_is_plan_only(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-position'])==0
    assert '"execute": false' in capsys.readouterr().out
    with pytest.raises(SystemExit):main(['probe-position','--execute'])


def test_successful_submission_without_motion_cannot_pass_acceptance():
    from evo_rlt.adapters.lerobot.rebot.position_probe import motion_result
    rows=[dict(elapsed_s=float(t),physical_deg=recipe(t,'leader').tolist()) for t in np.linspace(0,22,441)]
    assert motion_result(rows,'leader')['response_verified']
    for r in rows:r['physical_deg']=[0.]*7
    assert not motion_result(rows,'leader')['response_verified']
    assert motion_result(rows,'follower')['response_verified']
    for r in rows:
        if r['elapsed_s']>=20:r['physical_deg'][0]=.4
    assert not motion_result(rows,'follower')['response_verified']
