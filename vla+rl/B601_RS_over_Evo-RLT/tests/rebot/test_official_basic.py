import json
from types import SimpleNamespace
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import official_basic as mod
from evo_rlt.adapters.lerobot.rebot import manual_control as ctl
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected


def test_lock_requires_armed_sustained_motion_and_relocks_new_pose():
    lock = ctl.VelocityLock(np.zeros(7))
    q = np.full(7, 3.)
    speed = np.full(7, 2.)
    for t in np.arange(0, 1, .02):
        assert np.array_equal(lock.update(t,q,speed,allow_follow=False),np.zeros(7))
    for t in np.arange(1, 1.2, .02):
        lock.update(t,q,speed,allow_follow=True)
    assert lock.state=='FOLLOW'
    for t in np.arange(1.2, 1.5, .02):
        lock.update(t,q,np.zeros(7),allow_follow=False)
    assert lock.state=='LOCKED'
    assert np.array_equal(lock.update(1.6,q+1,np.zeros(7),allow_follow=False),q)


def test_capture_preserves_static_torque_and_never_targets_home():
    q = np.array([1.,5.,15.,-3.,-3.,0.,0.])
    target = q+np.array([.1,.2,.4,.1,.1,0.,0.])
    ff = np.array([0.,1.5,6.5,1.9,0.,0.])
    hold = ctl.CaptureHold(10,q,target,ff,mod.OFFICIAL_KP,mod.OFFICIAL_KD)
    expected = mod.OFFICIAL_KP*np.deg2rad(target[:6]-q[:6])+ff
    for t in np.linspace(10,15,100):
        p,f,kp,kd = hold.frame(t)
        assert np.allclose(kp*np.deg2rad(p[:6]-q[:6])+f,expected)
        assert np.all(kd>=mod.OFFICIAL_KD) and not np.allclose(p,0)
    p,f,kp,kd = hold.frame(15)
    assert np.array_equal(f,np.zeros(6))
    assert np.array_equal(kp,ctl.KP) and np.array_equal(kd,ctl.KD)


@pytest.mark.parametrize('direction',[-1.,1.])
def test_slow_displacement_unlocks_symmetrically(direction):
    lock=ctl.VelocityLock(np.zeros(7))
    q=np.zeros(7)
    v=np.zeros(7);v[2]=direction*.4
    for t in np.arange(0,2,.02):
        q[2]=direction*.4*t
        lock.update(t,q,v,allow_follow=True)
    assert lock.state=='FOLLOW'
    assert abs(lock.target[2])>.7
    for t in np.arange(2,2.4,.02):
        lock.update(t,q,np.zeros(7),allow_follow=True)
    assert lock.state=='LOCKED'


def test_arming_existing_hold_error_does_not_unlock():
    lock=ctl.VelocityLock(np.zeros(7))
    q=np.full(7,.7)
    for t in np.arange(0,1,.02):
        lock.update(t,q,np.full(7,.3),allow_follow=True)
    assert lock.state=='LOCKED'


def test_manual_envelope_is_symmetric_about_actual_start():
    origin=np.array([0.,4.5,10.85,-5.,-4.,0.,0.])
    for direction in (-1,1):
        q=origin.copy();q[2]+=direction*5.3
        ctl.check_manual_excursion(q,origin,mod.MANUAL_EXCURSION_DEG)
        q[2]=origin[2]+direction*8.1
        with pytest.raises(CommandRejected,match='envelope'):
            ctl.check_manual_excursion(q,origin,mod.MANUAL_EXCURSION_DEG)


def test_thermal_admission_and_pretrip_preserve_hard_limit():
    reports={'leader':dict(samples=[{1:dict(temperature_c=64.99)}])}
    ctl.check_start_temperature(reports)
    reports['leader']['samples'][0][1]['temperature_c']=65.
    with pytest.raises(CommandRejected,match='cool all motors'):
        ctl.check_start_temperature(reports)
    ctl.thermal_pretrip(64.99,'push_one')
    with pytest.raises(CommandRejected,match='Thermal automatic return'):
        ctl.thermal_pretrip(65.,'push_one')
    ctl.thermal_pretrip(65.,'fault_hold')
    ctl.thermal_pretrip(65.,'return_hold')


def test_free_plan_has_no_gesture_or_amplitude_test_gate(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot import load_hold
    monkeypatch.setattr(load_hold,'load_plan',lambda **kw:dict(reference=[0.]*7,source='recorded'))
    plan=mod.plan(free=True)
    assert plan['stage']=='official-free'
    assert plan['amplitude_test_limit_deg'] is None and plan['gesture_timer_s'] is None
    assert 'manual_excursion_deg' not in plan['stop']
    assert plan['feedforward_caps_nm']==[36.,36.,36.,14.,14.,14.]
    assert plan['full_workspace_gravity_validated'] is False
    assert mod.manual_ff_caps().tolist()==[2.,9.,9.,3.5,2.,2.]


def test_soft_damping_is_symmetric_bounded_and_only_dissipates():
    positive=ctl.HandGuideDamping();negative=ctl.HandGuideDamping()
    for t in np.arange(0,1,.02):
        v=np.full(7,min(18.,t*40))
        kp=positive.update(t,v);kn=negative.update(t,-v)
        assert np.allclose(kp,kn)
        assert np.all(kp>=ctl.COMPLIANT_KD) and np.all(kp<=ctl.KD)
        assert np.all(-kp*np.deg2rad(v[:6])**2<=0)
    assert np.allclose(kp,ctl.KD)
    first=positive.update(1.,np.zeros(7))
    assert np.all(first>ctl.COMPLIANT_KD)
    for t in np.arange(1.02,1.6,.02):last=positive.update(t,np.zeros(7))
    assert np.allclose(last,ctl.COMPLIANT_KD)


def test_free_scope_uses_shared_torque_limits_without_weakening_probe():
    from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    scope=CompensationProbeScope.__new__(CompensationProbeScope)
    scope.robot=SimpleNamespace(config=SimpleNamespace(joint_limits={j:(-1,100) for j in JOINTS}))
    scope.pending=scope.current=None
    ff=np.array([0.,12.,10.,4.,0.,0.])
    scope.stage='official-basic'
    with pytest.raises(CommandRejected,match='envelope'):
        scope.authorize_official_frame(np.zeros(7),ff,mod.OFFICIAL_KP,mod.OFFICIAL_KD)
    scope.stage='official-free'
    scope.authorize_official_frame(np.zeros(7),ff,mod.OFFICIAL_KP,mod.OFFICIAL_KD)
    assert np.array_equal(scope.pending[1],ff)
    scope.pending=None
    ff[1]=36.1
    with pytest.raises(CommandRejected,match='envelope'):
        scope.authorize_official_frame(np.zeros(7),ff,mod.OFFICIAL_KP,mod.OFFICIAL_KD)


@pytest.mark.parametrize('deflection,light_drag',[(False,False),(True,False),(True,True)])
def test_free_session_can_reverse_beyond_eight_degrees_and_ninety_seconds(monkeypatch,tmp_path,deflection,light_drag):
    from evo_rlt.adapters.lerobot.rebot import manual_session as session
    from evo_rlt.adapters.lerobot.rebot import native_manual,load_hold,reference_dose
    from contextlib import nullcontext
    timer=[0.]
    monkeypatch.setattr(session.time,'monotonic',lambda:timer[0])
    monkeypatch.setattr(session.time,'sleep',lambda dt:timer.__setitem__(0,timer[0]+.04))
    monkeypatch.setattr(session,'homing_deadline',lambda seconds:nullcontext())
    monkeypatch.setattr(load_hold,'load_plan',lambda **kw:dict(reference=[0.]*7,source='fake'))
    monkeypatch.setattr(reference_dose,'recipe',lambda age:(np.zeros(7),))
    def feedback():
        q=np.zeros(7)
        if 100<timer[0]<=120:q[2]=timer[0]-100
        elif 120<timer[0]<=140:q[2]=140-timer[0]
        return q,{'temperature_max':30.}
    scope=SimpleNamespace(stage='official-free',gravity=lambda q:np.zeros(6),pending=None)
    scope.authorize_official_frame=lambda *a:None
    robot=SimpleNamespace(_compensation_probe=scope,sft_home=SimpleNamespace(feedback=lambda:SimpleNamespace(refresh_disabled=feedback)),
        config=SimpleNamespace(port='fake',joint_limits={j:(-10,90) for j in session.JOINTS},
           gripper_mit_kp=12.,gripper_mit_kd=.05,gripper_mit_torque_limit=3.5))
    class Sender:
        def __init__(self,robot):pass
        def prepare(self,*a,**kw):pass
        def send(self):pass
        def reset(self):pass
    class Wire:
        def __init__(self,*a,**kw):self.seen=set(range(1,8));self.peak_ff={};self.last={}
        def check(self):pass
        def close(self):pass
    monkeypatch.setattr(native_manual,'NativeManualSender',Sender)
    monkeypatch.setattr(mod,'OfficialWireAudit',Wire)
    original_poll=ctl.OperatorMailbox.poll
    def poll(box,allowed):
        if box.phase=='ready_free':ctl.operator_command(tmp_path,'push')
        if box.phase=='free_guidance' and timer[0]>=200:ctl.operator_command(tmp_path,'home')
        assert timer[0]<210
        return original_poll(box,allowed)
    monkeypatch.setattr(ctl.OperatorMailbox,'poll',poll)
    calibration={str(i):dict(friction_nm=.2) for i in (2,3,4)}
    rows,result,_=session.run(robot,lambda *a,**kw:None,tmp_path,
        previous_calibration=(np.ones(6),calibration),free=True,deflection=deflection,light_drag=light_drag)
    assert result['fault'] is None and result['passed'] is None
    assert result['measured_excursion_deg'][2]>19.9
    assert result['follow_frames']>0 and result['locked_frames']>0
    manual=[r for r in rows if r['phase']=='free_guidance']
    assert manual[-1]['elapsed_s']-manual[0]['elapsed_s']>120.
    if deflection:
        assert all(np.allclose(r['position_kp'],ctl.KP) for r in rows)
        if light_drag:
            from evo_rlt.adapters.lerobot.rebot.deflection_guide import LIGHT_KD
            assert all(np.all(np.array(r['position_kd'])>=LIGHT_KD-1e-9) and np.all(np.array(r['position_kd'])<=np.array(ctl.KD)+1e-9) for r in rows)
            assert any(r['position_kd'][1]<ctl.KD[1] for r in manual)
            returned=[r for r in rows if r['phase']=='return_hold']
            assert np.allclose(returned[-1]['position_kd'],ctl.KD)
        else:assert all(np.allclose(r['position_kd'],ctl.KD) for r in rows)
        followed=[r for r in manual if r['lock_state']=='FOLLOW']
        assert all(abs(r['target_physical_deg'][2]-r['physical_deg'][2])>.5 for r in followed)
        assert all(r['guidance_controller']=='deflection' for r in rows)


def test_deflection_plan_keeps_native_support_without_claiming_touch_sensing(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot import load_hold
    monkeypatch.setattr(load_hold,'load_plan',lambda **kw:dict(reference=[0.]*7,source='recorded'))
    p=mod.plan(free=True,deflection=True)
    assert p['position_kp']==list(ctl.KP) and p['position_kd']==list(ctl.KD)
    assert p['automatic_touch_detection'] is False and p['full_workspace_gravity_validated'] is False
    assert p['amplitude_test_limit_deg'] is None and p['gesture_timer_s'] is None
    with pytest.raises(CommandRejected):mod.plan(deflection=True)
    light=mod.plan(free=True,deflection=True,light_drag=True)
    assert light['position_kp']==p['position_kp'] and light['stop']==p['stop']
    assert light['yield_torque_proxy_nm'][1:3]==[1.5,1.8]
    assert light['soft_speed_damping']['minimum_kd'][1:3]==[6.,6.]
    assert light['soft_speed_damping']['begin_deg_s']==[4.,4.,4.,12.,4.,4.]
    assert light['soft_speed_damping']['full_deg_s']==[12.,12.,12.,18.,12.,12.]
    assert light['yield_torque_proxy_nm'][3]==.625
    assert light['soft_speed_damping']['minimum_kd'][3]==2.8
    assert light['target_speed_limit_deg_s']==12.
    assert light['thermal']==p['thermal']
    with pytest.raises(CommandRejected):mod.plan(free=True,light_drag=True)


def calibration_rows():
    rows=[]
    model=np.array([0.,1.8,6.5,2.,0.,0.])
    scales=np.array([1.,.82,.98,.97,1.,1.])
    for axis in (1,2,3):
        for direction in (1,-1):
            for angle in np.linspace(5,11,241):
                q=np.zeros(7); q[axis]=angle
                v=np.zeros(7); v[axis]=direction*.8
                torque=model*scales
                torque[axis]+=direction*.25
                target=q.copy()
                target[:6]+=np.rad2deg((torque+np.asarray(ctl.KD)*np.deg2rad(v[:6]))/np.asarray(ctl.KP))
                rows.append(dict(axis=axis,direction=direction,q=q.tolist(),velocity=v.tolist(),
                                 target=target.tolist(),torques=[*torque,0.],model=model.tolist()))
    return rows,scales


def test_bidirectional_fit_removes_coulomb_friction():
    rows,expected=calibration_rows()
    scales,evidence=ctl.identify_gravity(rows)
    assert np.allclose(scales,expected)
    assert all(abs(x['friction_nm']-.25)<1e-8 for x in evidence.values())


def test_static_or_one_direction_cannot_qualify():
    rows,_=calibration_rows()
    with pytest.raises(CommandRejected,match='actual bidirectional'):
        ctl.identify_gravity([r for r in rows if r['direction']==1])
    for r in rows: r['q'][r['axis']]=8.
    with pytest.raises(CommandRejected,match='actual bidirectional'):
        ctl.identify_gravity(rows)


def test_calibration_route_continuous_and_bounded():
    ref=np.zeros(7)
    qs=np.array([ctl.calibration_target(t,ref)[0] for t in np.arange(0,90,.02)])
    assert np.max(np.abs(qs))<=3.
    assert np.max(np.abs(np.diff(qs,axis=0)))/.02<1.
    assert np.array_equal(ctl.calibration_target(90,ref)[0],ref)


def test_mailbox_stale_phase_ack_cannot_start_motion(tmp_path):
    box=ctl.OperatorMailbox(tmp_path)
    box.status('ready_one',allowed_actions=['push','home'])
    ctl.operator_command(tmp_path,'push')
    box.status('fault_hold',allowed_actions=['home'])
    assert box.poll(['home']) is None
    with pytest.raises(ValueError): ctl.operator_command(tmp_path,'push')
    ctl.operator_command(tmp_path,'home')
    assert box.poll(['home'])=='home'
    assert box.poll(['home']) is None


def test_position_difference_velocity_rejects_stale_interval():
    v=ctl.EncoderVelocity()
    v.update(1,np.zeros(7))
    raw,filtered=v.update(1.03,np.full(7,.3))
    assert np.allclose(raw,10) and np.allclose(filtered,5)
    with pytest.raises(CommandRejected,match='150 ms'):v.update(1.3,np.full(7,.4))


def test_reuse_requires_same_hardware_qualified_evidence_without_age_or_pose_expiry(tmp_path):
    root=tmp_path/'runs';source=root/'first';source.mkdir(parents=True)
    rows,expected=calibration_rows()
    scale,evidence=ctl.identify_gravity(rows)
    before={'leader':dict(calibration_sha256='zero-a',identity_rounds={'1':['device-a']})}
    (source/'preflight.json').write_text(json.dumps(before))
    summary=dict(final_all_disabled=True,plan=dict(recorded_pose=[0.]*7,calibration_contract=__import__('evo_rlt.adapters.lerobot.rebot.deflection_calibration',fromlist=['contract']).contract()),effects=dict(
        capture_verified=True,holds=dict(entry_hold=dict(passed=True)),calibration=evidence,fault=None))
    (source/'summary.json').write_text(json.dumps(summary))
    records=[dict(event='paired_gravity_identified',time=100.,scale=scale.tolist())]
    records += [dict(event='bidirectional_sample',**r) for r in rows]
    records += [dict(event='manual_sample',phase='entry_hold',elapsed_s=float(t),physical_deg=[0.]*7,
                     lock_state='LOCKED') for t in np.arange(110,118,.02)]
    (source/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
    found,_=ctl.reuse_local_calibration(source,before,[0.]*7,runs_root=root,now=200.)
    assert np.allclose(found,expected)
    # Free-mode summaries have no scripted release/hold checklist. Raw initial
    # hold evidence still qualifies, while a speed stop requires an explicit
    # operator observation bound to that exact fault event.
    summary['effects'].pop('holds')
    summary['effects']['fault']='CommandRejected: Hand-guidance speed guard: [20.5]'
    (source/'summary.json').write_text(json.dumps(summary))
    records += [dict(event='manual_fault_latched',time=120.,reason=summary['effects']['fault'])]
    (source/'events.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
    with pytest.raises(CommandRejected,match='initial hold'):
        ctl.reuse_local_calibration(source,before,[0.]*7,runs_root=root,now=200.)
    observation=dict(schema='evo-rlt.operator-speed-observation.v1',answer='continuous_hand_push',
                     source_run=source.name,fault_event_time=120.)
    (source/'operator_speed_observation.json').write_text(json.dumps(observation))
    found,_=ctl.reuse_local_calibration(source,before,[0.]*7,runs_root=root,now=200.)
    assert np.allclose(found,expected)
    ctl.reuse_local_calibration(source,before,[0.]*7,runs_root=root,now=100.+366*86400)
    ctl.reuse_local_calibration(source,before,[1.]*7,runs_root=root,now=200.)
    before['leader']['calibration_sha256']='zero-b'
    with pytest.raises(CommandRejected,match='binding changed'):
        ctl.reuse_local_calibration(source,before,[0.]*7,runs_root=root,now=200.)


def test_healthy_software_fault_holds_until_explicit_home(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import manual_session as session
    from evo_rlt.adapters.lerobot.rebot import native_manual,load_hold,reference_dose
    from contextlib import nullcontext
    timer=[0.]
    monkeypatch.setattr(session.time,'monotonic',lambda:timer[0])
    monkeypatch.setattr(session.time,'sleep',lambda dt:timer.__setitem__(0,timer[0]+dt))
    monkeypatch.setattr(session,'homing_deadline',lambda seconds:nullcontext())
    monkeypatch.setattr(load_hold,'load_plan',lambda:dict(reference=[0.,5.,14.,-3.,-3.,0.,0.]))
    monkeypatch.setattr(reference_dose,'recipe',lambda age:(np.zeros(7),))
    monkeypatch.setattr(mod,'plan',lambda **kw:{})
    q=np.array([0.,1.,2.,0.,0.,0.,0.])
    scope=SimpleNamespace(stage='official-basic',gravity=lambda q:np.zeros(6),pending=None)
    scope.authorize_official_frame=lambda *a:None
    feedback=SimpleNamespace(refresh_disabled=lambda:(q.copy(),{'temperature_max':30.}))
    robot=SimpleNamespace(_compensation_probe=scope,sft_home=SimpleNamespace(feedback=lambda:feedback),
        config=SimpleNamespace(port='fake',joint_limits={j:(-10,90) for j in session.JOINTS},
           gripper_mit_kp=12.,gripper_mit_kd=.05,gripper_mit_torque_limit=3.5))
    frames=[]
    class Sender:
        def __init__(self,robot):pass
        def prepare(self,target,**kw):frames.append((timer[0],target.copy(),kw))
        def send(self):pass
        def reset(self):pass
    class Wire:
        def __init__(self,channel,**kwargs):self.seen=set(range(1,8));self.peak_ff={};self.last={};self.once=False
        def check(self):
            if timer[0]>.5 and not self.once:
                self.once=True
                raise CommandRejected('injected software guard')
        def close(self):pass
    monkeypatch.setattr(native_manual,'NativeManualSender',Sender)
    monkeypatch.setattr(mod,'OfficialWireAudit',Wire)
    original_poll=ctl.OperatorMailbox.poll
    def poll(box,allowed):
        if box.phase=='fault_hold' and timer[0]>=10:
            ctl.operator_command(tmp_path,'home')
        assert timer[0]<20
        return original_poll(box,allowed)
    monkeypatch.setattr(ctl.OperatorMailbox,'poll',poll)
    events=[]
    rows,result,wire=session.run(robot,lambda event,**kw:events.append((event,kw)),tmp_path)
    assert timer[0]>=13.
    assert not result['passed']
    assert result['fault'].endswith('injected software guard')
    assert len([r for r in rows if r['phase']=='fault_hold'])>300
    assert sum(e=='operator_authorized_home_ready' for e,_ in events)==1
    assert all(e!='home_requested' for e,_ in events)
