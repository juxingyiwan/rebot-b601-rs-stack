"""Native additive feedforward admission and falsifiable A/B acceptance."""
from types import SimpleNamespace as NS
import math

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot.compensation_probe import (
    ANCHOR,FF_CAPS,CompensationProbeScope,NativeWireAudit,recipe,effect_result,holding_error_check,
)
from evo_rlt.adapters.lerobot.rebot.position_probe import PositionProbeScope,KP,KD
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,HomingLifecycle,ReleaseGuard
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from tests.rebot.test_position_probe import body,action


def candidate():
    r=body();r._position_probe=None
    s=CompensationProbeScope.__new__(CompensationProbeScope)
    PositionProbeScope.__init__(s,r,'leader')
    s.gravity=lambda q:np.array([0.,1.5,6.7,2.,0.,0.]);s.pending=None
    r._compensation_probe=s
    return r,s


def test_recipe_keeps_low_pose_full_position_gains_and_one_gravity_axis():
    targets=[]
    for t in np.linspace(0,54,5401):
        q,axis,a,phase=recipe(float(t));targets.append(q)
        assert axis in (None,1,2) and 0<=a<=.1
        assert np.all(q>=0) and np.all(q<=ANCHOR)
        assert np.all(q[[0,3,4,5,6]]==0)
    targets=np.asarray(targets)
    assert np.max(np.abs(np.diff(targets,axis=0))/.01)<.4
    assert np.array_equal(recipe(54)[0],np.zeros(7))
    assert recipe(19)[2]==.1 and recipe(37)[2]==.1
    with pytest.raises(CommandRejected):recipe(55)


def test_candidate_frame_cannot_send_wrong_target_or_unbounded_model_torque():
    r,s=candidate();target,ff,*_=s.prepare_frame(19.,[0.]*7)
    assert np.allclose(ff,np.array([0.,.15,0.,0.,0.,0.]),rtol=0,atol=1e-12)
    assert np.all(np.abs(ff)<=FF_CAPS)
    with pytest.raises(CommandRejected,match='recipe'):
        r.sft_home.send(lambda _:pytest.fail('bad target sent'),action([0.]*7))
    assert s.pending is None and s.current is None
    s.gravity=lambda q:np.array([0.,100.,0.,0.,0.,0.])
    with pytest.raises(CommandRejected,match='candidate range'):s.prepare_frame(19.,[0.]*7)


def test_bad_complete_parameters_are_rejected_before_first_motor_packet():
    r,s=candidate();target,ff,*_=s.prepare_frame(19.,[0.]*7)
    with pytest.raises(CommandRejected,match='complete authorized'):
        s.validate_prepared(target,[0.]*6,KD,ff,0.)
    with pytest.raises(CommandRejected,match='complete authorized'):
        s.validate_prepared(target,KP,KD,ff*2.,0.)
    s.validate_prepared(target,KP,KD,ff,0.)
    sent=[]
    motor=ReleaseGuard(NS(send_mit=lambda *a:sent.append(a)),r.sft_home,'shoulder_lift')
    with pytest.raises(CommandRejected):motor.send_mit(0.,0.,0.,10.,10.)
    assert not sent


def test_native_sender_uses_same_motor_handles_and_leaves_real_position_config_intact():
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.native_manual import NativeManualSender
    r,s=candidate();r.config=plugin.SeeedB601RSFollowerConfig(port='can1',cameras={})
    r.motor_type='rs';r.motor_names=list(JOINTS);r.bus=NS(poll_feedback_once=lambda:None);r.is_connected=True
    r._check_motor_temperatures=lambda *a,**k:None
    sent=[]
    r.motors={j:ReleaseGuard(NS(get_state=lambda:NS(pos=0.,vel=0.,torq=0.),request_feedback=lambda:None,
        send_mit=lambda *args,j=j:sent.append((j,args))),r.sft_home,j) for j in JOINTS}
    sender=NativeManualSender(r)
    target,ff,*_=s.prepare_frame(19.,[0.]*7)
    kwargs=dict(kp=KP,kd=KD,gravity=ff,gripper_kp=12.,gripper_kd=.05,gripper_feedforward_limit=3.5)
    bad=dict(kwargs,gravity=ff*2.)
    with pytest.raises(CommandRejected,match='complete authorized'):sender.prepare(target,**bad)
    assert not sent
    sender.prepare(target,**kwargs);sender.send()
    assert len(sent)==7 and sent[1][1][4]==pytest.approx(.15)
    assert sender.motors is r.motors and sender.bus is r.bus
    assert r.config.gravity_compensation is False
    assert tuple(r.config.mit_kp[j] for j in JOINTS[:6])==KP
    assert s.pending is None and s.current is None


def test_actual_wire_values_are_decoded_in_manufacturer_units():
    # Manufacturer private-protocol type-1: 150/5000 Kp, 10/100 Kd.
    d=NativeWireAudit.decode((1<<24)|(32767<<8)|2,bytes.fromhex('8000800007ae1999'))
    assert d['motor_id']==2 and abs(d['kp']-150.)<.09 and abs(d['kd']-10.)<.003
    assert abs(d['ff_nm'])<.001
    # rs-00: 50/500 Kp and 5/5 Kd.
    d=NativeWireAudit.decode((1<<24)|(32767<<8)|4,bytes.fromhex('800080001999ffff'))
    assert abs(d['kp']-50.)<.01 and d['kd']==5.


def test_wire_gain_mismatch_stops_before_any_gravity_approval():
    msg=NS(is_error_frame=False,is_extended_id=True,is_remote_frame=False,
        arbitration_id=(1<<24)|(32767<<8)|2,data=bytes.fromhex('800080004cccffff'))
    observer=NativeWireAudit.__new__(NativeWireAudit);observer.seen=set();observer.last={}
    queue=[msg];observer.bus=NS(recv=lambda **k:queue.pop(0) if queue else None)
    with pytest.raises(CommandRejected,match='gain encoding'):observer.check()
    assert not observer.seen


def baseline_rows():
    rows=[]
    for t in np.arange(8.,10.,.05):rows.append(dict(elapsed_s=float(t),physical_deg=(ANCHOR-np.array([0.,.3,.3,0.,0.,0.,0.])).tolist()))
    return rows


def test_wrong_direction_effect_causes_sustained_error_trip_without_releasing():
    rows=baseline_rows();q=ANCHOR.copy();q[1]-=.6
    bad=holding_error_check(rows,'shoulder_5',q,ANCHOR,12.,None)
    assert bad==12.
    with pytest.raises(CommandRejected,match='increased the holding error'):
        holding_error_check(rows,'shoulder_5',q,ANCHOR,12.41,bad)
    q[1]=ANCHOR[1]-.1
    assert holding_error_check(rows,'shoulder_5',q,ANCHOR,13.,bad) is None


def test_zero_response_or_worse_response_does_not_pass_compensation_acceptance():
    def rows(improvement):
        result=[]
        baseline=ANCHOR-np.array([0.,.3,.3,0.,0.,0.,0.])
        shoulder=baseline.copy();shoulder[1]+=improvement
        elbow=baseline.copy();elbow[2]+=improvement
        for a,b,q in ((8,10,baseline.tolist()),(20,22,shoulder.tolist()),
                       (26,28,baseline.tolist()),(38,40,elbow.tolist())):
            for t in np.arange(a,b,.05):result.append(dict(elapsed_s=float(t),physical_deg=q,feedforward_nm=[0.,.15,.67,0.,0.,0.]))
        return result
    assert all(v['passed'] for v in effect_result(rows(.1)).values())
    assert not any(v['passed'] for v in effect_result(rows(0.)).values())
    assert not any(v['passed'] for v in effect_result(rows(-.1)).values())
    assert not any(v['passed'] for v in effect_result([]).values())


def test_general_runtime_cannot_use_the_compensation_scope():
    from evo_rlt.adapters.lerobot.rebot.dual_control import B601ArmRuntime
    r,s=candidate()
    with pytest.raises(CommandRejected,match='position probe'):B601ArmRuntime(r,'leader')


def test_compensation_default_cli_is_plan_only(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['probe-compensation'])==0
    assert '"execute": false' in capsys.readouterr().out
    with pytest.raises(SystemExit):main(['probe-compensation','--execute'])


def test_compensation_failure_retains_original_native_shutdown_home():
    from tests.rebot.test_lifecycle import fixture_robot
    r,calls=fixture_robot();_,scope=candidate();r._compensation_probe=scope
    r.disconnect()
    assert calls.index('home:shutdown')<calls.index('home_verified')<calls.index('disable')


def test_actual_registered_constructor_reuses_native_model_without_can():
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    a=registration('leader')
    cfg=plugin.SeeedB601RSFollowerConfig(id=a['robot_id'],port=a['interface'],
        calibration_dir=a['calibration'].parent,cameras={})
    r=make_follower(cfg,lambda *a,**k:None,lock_owned=True,
        registered_role='leader',operation='compensation_probe')
    assert r.bus is None and not r.sft_home.ready
    _,ff,*_=r._compensation_probe.prepare_frame(37.,[0.]*7)
    assert .6<ff[2]<.8
    assert r.config.gravity_compensation is False


def test_compensation_permission_does_not_unlock_runtime(monkeypatch,tmp_path):
    import json
    from evo_rlt.adapters.lerobot.rebot import access
    f=tmp_path/'configs/hardware/b601_execution_inhibit.json';f.parent.mkdir(parents=True)
    f.write_text(json.dumps(dict(inhibited=True,native_position_probe_allowed=True)))
    monkeypatch.setattr(access,'PROJECT_ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='inhibited'):access.require_hardware_available('compensation_probe')
    f.write_text(json.dumps(dict(inhibited=True,native_position_probe_allowed=True,native_compensation_probe_allowed=True)))
    access.require_hardware_available('compensation_probe')
    with pytest.raises(RuntimeError,match='inhibited'):access.require_hardware_available('runtime')
