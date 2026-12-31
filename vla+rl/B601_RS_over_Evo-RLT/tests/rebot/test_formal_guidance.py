"""Shared-kernel and formal handoff regression tests; fake motors only."""
import copy
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import guidance_leader as mod, dual_control
from evo_rlt.adapters.lerobot.rebot.guidance import (
    SupportedGuidance, accepted_parameters, validate_parameters, entry_frame)
from evo_rlt.adapters.lerobot.rebot.deflection_guide import (
    DeflectionGuide, LIGHT_YIELD_NM, LIGHT_KD,
    LIGHT_DAMPING_BEGIN_DEG_S, LIGHT_DAMPING_FULL_DEG_S)
from evo_rlt.adapters.lerobot.rebot.manual_control import HandGuideDamping, smooth
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_control import plant
from tests.rebot.test_leader import native_config, FakeNativeSender


def parameters():
    return dict(accepted_parameters(),gripper_mode='native_hold',qualified_calibration=dict(
        scale=[1.]*6,identified_at=0.,expires_at=1800.,source='runs/rebot_gravity_manual/simulated'))


def runtime(monkeypatch):
    clock=[1.]
    monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0],time=lambda:clock[0],
                                    sleep=lambda dt:clock.__setitem__(0,clock[0]+dt)))
    monkeypatch.setattr(dual_control,'time',NS(monotonic=lambda:clock[0]))
    robot,state=plant();native_config(robot)
    state['temperature']=25.
    robot.sft_home.feedback=lambda:NS(refresh_disabled=lambda:(state['physical'].copy(),
                                             {'temperature_max':state['temperature']}))
    rt=mod.DeflectionLeaderRuntime(robot,'leader',trial=parameters(),
        gravity=lambda q:np.array([0.,1.,1.,.2,0.,0.]),sender_factory=FakeNativeSender)
    return rt,state,clock


def enter(rt,clock):
    rt.prepare(epoch=rt.last_epoch+1,physical=[0.]*7,mode='manual')
    rt.commit(epoch=rt.last_epoch+1)
    for _ in range(805):
        clock[0]+=.02;rt.tick()
    assert rt.ready


def test_shared_kernel_replays_prior_algorithm_exactly_through_both_directions():
    bounds=np.array([[-180.,270.]]*7)
    shared=SupportedGuidance(np.zeros(7),bounds)
    old=DeflectionGuide(np.zeros(7),kp=KP,yield_nm=LIGHT_YIELD_NM,bounds=bounds)
    damping=HandGuideDamping(floor=LIGHT_KD,begin_deg_s=LIGHT_DAMPING_BEGIN_DEG_S,
                              full_deg_s=LIGHT_DAMPING_FULL_DEG_S)
    for t in np.arange(0,20,.02):
        q=np.r_[3*np.sin(t+np.arange(6)),30.]
        speed=np.r_[14*np.cos(t+np.arange(6)),0.]
        active=2<t<18
        target,ff,kp,kd=shared.frame(t,q,speed,np.ones(6),allow_follow=active)
        np.testing.assert_array_equal(target,old.update(t,q,speed,allow_follow=active))
        np.testing.assert_array_equal(kd,damping.update(t,speed))
        np.testing.assert_array_equal(shared.force_proxy_nm,old.force_proxy_nm)
        assert shared.state==old.state and target[6]==0.
        np.testing.assert_array_equal(kp,KP)


def test_shared_entry_ramp_preserves_prior_math_and_initial_static_torque():
    base=np.arange(7,dtype=float);old_target=base+.5
    origin=(base,old_target,np.ones(6),np.array(KP),np.array(KD))
    for age in np.linspace(0,8,81):
        target,ff,kp,kd=entry_frame(age,origin,np.full(6,2.))
        a=smooth(age/8.)
        np.testing.assert_array_equal(ff,(1-a)*origin[2]+a*np.full(6,2.))
        expected=base.copy();expected[:6]+=np.rad2deg((1-a)*origin[3]*np.deg2rad(old_target[:6]-base[:6])/kp)
        np.testing.assert_allclose(target,expected,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(kd,(1-a)*origin[4]+a*LIGHT_KD)


@pytest.mark.parametrize('key,value',[
    ('manual_kp',[15.]*6),('damping',[2.5]*6),('transition_seconds',2.),
    ('target_speed_deg_s',13.),('thermal_pretrip_c',70.),
    ('damping_begin_deg_s',[4.]*6),('gripper_mode','free'),('transition_seconds','8')])
def test_formal_profile_cannot_silently_select_old_gains_or_weaken_guards(key,value):
    data=parameters();data[key]=value
    with pytest.raises(ValueError):validate_parameters(data)


def test_prepare_is_read_only_and_entry_has_complete_ramp_and_hold(monkeypatch):
    rt,state,clock=runtime(monkeypatch)
    rt.prepare(epoch=1,physical=[0.]*7,mode='manual')
    assert not state['calls'] and rt.started is None and rt.velocity.previous is None
    assert rt.sender.prepared is None
    rt.pending=None  # simulated peer abort: no controller state to undo
    enter(rt,clock)
    before=copy.deepcopy(rt.guide.guide.__dict__)
    rt.prepare(epoch=2,physical=[0.]*7,mode='manual')
    for key,value in before.items():
        np.testing.assert_equal(rt.guide.guide.__dict__[key],value)
    assert rt.snapshot()['manual_transition_timeout_s']==20.
    assert rt.snapshot()['gripper_mode']=='native_hold'


def test_manual_release_preserves_torque_then_rejoins_native_position(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    # Fresh measured deflection, with target left at its last applied value.
    state['physical'][:6]=.3
    old=tuple(x.copy() for x in rt.last_frame)
    target=state['physical'].copy()
    clock[0]+=.02
    rt.prepare(epoch=2,physical=target,mode='position');rt.commit(epoch=2)
    first=rt.sender.history[-1]
    old_torque=old[2]*np.deg2rad(old[0][:6]-target[:6])+old[1]
    new_torque=first['kp']*np.deg2rad(first['physical'][:6]-target[:6])+first['gravity']
    np.testing.assert_allclose(new_torque,old_torque,atol=1e-12)
    assert not rt.snapshot()['position_ready']
    for _ in range(205):clock[0]+=.02;rt.tick()
    assert rt.snapshot()['position_ready'] and rt.mode=='position'
    np.testing.assert_array_equal(rt.sender.history[-1]['physical'],target)
    np.testing.assert_array_equal(rt.sender.history[-1]['gravity'],np.zeros(6))
    assert state['calls'][-1][0]=='position'


def test_transaction_ticks_do_not_differentiate_sub_millisecond_encoder_quantization(monkeypatch):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    previous=rt.velocity.previous[0]
    clock[0]+=.0001;state['physical'][3]+=.022;rt.tick()
    assert rt.velocity.previous[0]==previous
    clock[0]+=.02;rt.tick()
    assert rt.velocity.previous[0]==clock[0]


@pytest.mark.parametrize('cause',['speed','stale'])
def test_soft_fault_cleanup_preserves_support_instead_of_disabling_or_homing(monkeypatch,cause):
    rt,state,clock=runtime(monkeypatch);enter(rt,clock)
    if cause=='speed':state['physical'][3]+=1.
    clock[0]+=.2 if cause=='stale' else .02
    rt.tick()
    assert rt.snapshot()['protective_hold'] and rt.fault
    rt.prepare_shutdown(rt.fault)
    assert rt.robot._native_home_inhibited
    assert rt.fault and not rt.ready
    np.testing.assert_array_equal(rt.robot.sft_home.hold_target,rt.last_frame[0])
    np.testing.assert_array_equal(rt.last_frame[1],np.zeros(6))
    np.testing.assert_array_equal(rt.last_frame[2],KP)
    assert all(call[0]!='position' for call in state['calls'])


def test_pending_formal_profile_rejects_before_loading_any_calibration():
    from pathlib import Path
    from evo_rlt.adapters.lerobot.rebot.guidance_profile import read_profile,load_commissioned
    if not (Path(__file__).resolve().parents[2]/'configs/hardware/dual_rebot_deflection_pending.json').is_file():
        pytest.skip('Lab-local dual_rebot_deflection_pending.json not present in public overlay checkout')
    profile=read_profile('configs/hardware/dual_rebot_deflection_pending.json')
    assert profile['controller']==accepted_parameters()['controller']
    assert profile['calibration_run'] is None and not profile['commissioned']
    with pytest.raises(ValueError,match='commissioning'):
        load_commissioned(profile['profile_path'])


@pytest.mark.parametrize('change',[None,'uid','zero','model','code','expired','pose','hand','weak_profile'])
def test_formal_calibration_recomputes_and_binds_existing_validator(tmp_path,monkeypatch,change):
    import json
    from evo_rlt.adapters.lerobot.rebot import guidance_profile as profiles,deflection_calibration as cal,load_hold
    from evo_rlt.adapters.lerobot.rebot.manual_control import identify_gravity
    from tests.rebot.test_deflection_calibration import source_files,save
    source,before,binding,summary,records,_=source_files(tmp_path)
    # Move only this synthetic test fixture into the required formal layout.
    parent=tmp_path/'runs/rebot_gravity_manual';parent.mkdir()
    source=parent/'measured';source.mkdir()
    before['leader']['identity_rounds']={'1':[['uid-a'],['uid-a']]}
    scale,evidence=identify_gravity([r for r in records if r['event']=='bidirectional_sample'],
        deflection_yield_nm=LIGHT_YIELD_NM)
    summary['plan'].update(yield_torque_proxy_nm=LIGHT_YIELD_NM.tolist(),position_kd=LIGHT_KD.tolist())
    summary['effects']['calibration']=evidence;records[0].update(scale=scale.tolist(),evidence=evidence)
    for r in records:
        if r['event']=='manual_sample':r['position_kd']=LIGHT_KD.tolist()
    arm={'calibration_sha256':'zero-a','motor_identities':{'1':'uid-a'}}
    if change=='uid':arm['motor_identities']['1']='wrong'
    if change=='zero':arm['calibration_sha256']='changed'
    expected=copy.deepcopy(binding)
    if change=='model':expected['hardware']['model']='other-model'
    if change=='code':expected['source_audit']={'python':'other-code'}
    if change=='pose':summary['plan']['recorded_pose']=[17.]*7
    if change=='hand':summary['effects']['free_samples']=1
    if change=='weak_profile':summary['plan']['yield_torque_proxy_nm']=[2.]*6
    save(source,before,summary,records)
    monkeypatch.setattr(profiles,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(profiles,'registration',lambda *a,**k:arm)
    monkeypatch.setattr(cal,'contract',lambda:expected)
    monkeypatch.setattr(load_hold,'load_plan',lambda:{'reference':[0.]*7})
    data={'calibration_run':'runs/rebot_gravity_manual/measured'}
    if change in ('uid','zero','model','hand','weak_profile'):
        with pytest.raises(CommandRejected):profiles.qualify(data,root=tmp_path,now=200.)
    else:
        result=profiles.qualify(data,root=tmp_path,now=1901. if change=='expired' else 200.)
        np.testing.assert_array_equal(result['scale'],scale)
        assert result['expires_at'] is None and len(result['source_sha256'])==3
        assert result['validity_policy']=='hardware-and-control-bound'


def test_pair_uses_requested_five_degree_arm_and_gripper_alignment(pair):
    pair.prepare();pair.connect()
    np.testing.assert_array_equal(pair.control.alignment_tolerance,[5.]*7)
    snapshots=pair.control._snapshots()
    snapshots['leader']['physical'][1]=4.99
    pair.control._aligned(snapshots)
    snapshots['leader']['physical'][1]=5.01
    with pytest.raises(CommandRejected):pair.control._aligned(snapshots)
    snapshots['leader']['physical'][1]=0.
    snapshots['leader']['physical'][6]=5.01
    with pytest.raises(CommandRejected):pair.control._aligned(snapshots)


# Real coordinator, spawned simulated owners, current formal controller.
try:
    from tests.rebot.test_session import pair
except ModuleNotFoundError as _exc:
    if _exc.name != 'lerobot' and not (_exc.name or '').startswith('lerobot.'):
        raise

    @pytest.fixture
    def pair():
        pytest.skip(f'{_exc.name} not installed')


def formal_simulated_runtime(robot,spec):
    if spec.role!='leader':return dual_control.B601ArmRuntime(robot,spec.role)
    native_config(robot)
    original=robot.sft_home.feedback
    class Monitor:
        def refresh_disabled(self):
            q,health=original().refresh_disabled()
            return q,dict(health,temperature_max=25.)
    robot.sft_home.feedback=lambda:Monitor()
    data=parameters();data['qualified_calibration'].update(identified_at=time.time(),expires_at=time.time()+1800.)
    return mod.DeflectionLeaderRuntime(robot,spec.role,trial=data,
        gravity=lambda q:np.zeros(6),sender_factory=FakeNativeSender)


def test_real_pair_transaction_waits_for_v3_entry_and_position_release(pair):
    from dataclasses import replace
    pair.owners=tuple(replace(owner,runtime_factory=formal_simulated_runtime) for owner in pair.owners)
    pair.prepare();pair.connect()
    pair.set_manual(True)
    assert pair.snapshots()['leader']['manual_ready']
    pair.send(pair.action())
    pair.set_manual(False)
    assert pair.snapshots()['leader']['position_ready']
    pair.park()


def test_old_wrist_profile_cannot_silently_authorize_lighter_controller():
    data=parameters();data['controller']='native_deflection_wrist_curve_v1'
    data['yield_torque_proxy_nm'][3]=.8;data['damping'][3]=3.
    with pytest.raises(ValueError):validate_parameters(data)
