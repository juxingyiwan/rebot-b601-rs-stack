from contextlib import nullcontext
from types import SimpleNamespace as NS
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import support_probe as mod
from evo_rlt.adapters.lerobot.rebot import manual_session as session
from evo_rlt.adapters.lerobot.rebot import manual_control as ctl
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected


@pytest.mark.parametrize('pose',mod.POSES)
def test_bound_project_route_is_slow_continuous_and_retains_native_profile(pose):
    p=mod.load(pose)
    t=np.arange(0,p.route_seconds,.01)
    q=np.array([p.route(x) for x in t])
    v=np.diff(q,axis=0)/.01
    assert np.max(np.abs(v))<=3.001
    assert np.max(np.abs(np.diff(v,axis=0)/.01))<=6.01
    assert np.array_equal(p.route(0),p.points[0])
    assert np.array_equal(p.route(p.route_seconds),p.target)
    assert p.plan()['feedforward_nm']==[0.]*6
    for axis in (1,2):
        values=[p.sweep(t) for t in np.arange((axis-1)*30,axis*30,.02)]
        assert {d for _,_,d in values}=={-1,0,1}
        assert np.ptp([q[axis] for q,_,_ in values])<=6.00001
    assert np.array_equal(p.sweep(60)[0],p.target)


def test_support_scope_rejects_gravity_and_compliant_gains():
    from evo_rlt.adapters.lerobot.rebot.compensation_probe import CompensationProbeScope
    s=CompensationProbeScope.__new__(CompensationProbeScope)
    s.stage='official-free';s.pending=s.current=None
    s.robot=NS(_support_measurement_only=True,config=NS(joint_limits={j:(-145,200) for j in mod.JOINTS}))
    for kp,ff in [(np.full(6,15.),np.zeros(6)),(mod.KP,np.ones(6))]:
        with pytest.raises(CommandRejected,match='native position'):
            s.authorize_official_frame(np.zeros(7),ff,kp,mod.KD)
    s.authorize_official_frame(np.zeros(7),np.zeros(6),mod.KP,mod.KD)


def test_signed_paired_measurement_and_no_contact_no_qualification():
    rows=[]
    for axis,model in [(1,-3.),(2,6.)]:
        for direction in (-1,1):
            for angle in np.linspace(20,26,241):
                q=np.zeros(7);q[axis]=angle
                v=np.zeros(7);v[axis]=direction*.8
                torque=model+.3+direction*.2
                target=q.copy();target[axis]+=np.rad2deg((torque+mod.KD[axis]*np.deg2rad(v[axis]))/mod.KP[axis])
                g=np.zeros(6);g[axis]=model
                reported=np.zeros(7);reported[axis]=torque
                rows.append(dict(support_axis=axis,support_direction=direction,
                    encoder_velocity_deg_s=v,physical_deg=q,target_physical_deg=target,
                    native_gravity_prediction_nm=g,reported_torque_nm=reported))
    report=mod.review(rows,complete=True,clearance_confirmed=True,fault=None)
    assert report['measurement_qualified'] and report['passed'] is None
    for axis in report['axes'].values():
        assert len(axis['matched_bins'])>=5
        assert all(abs(p['residual_nm']-.3)<1e-8 and abs(p['friction_nm']-.2)<1e-8 for p in axis['matched_bins'])
    assert not mod.review(rows,complete=True,clearance_confirmed=False,fault=None)['measurement_qualified']
    assert not mod.review(rows[::2],complete=False,clearance_confirmed=True,fault=None)['measurement_qualified']
    assert not mod.review([r for r in rows if r['support_direction']==1],complete=True,clearance_confirmed=True,fault=None)['measurement_qualified']


@pytest.mark.parametrize('software_fault',[False,True])
def test_native_session_waits_for_clearance_and_explicit_home(monkeypatch,tmp_path,software_fault):
    from evo_rlt.adapters.lerobot.rebot import load_hold,reference_dose,native_manual,official_basic
    clock=[0.];state=dict(phase='approach',at=0.);q=np.array([1.,10.,15.,-5.,-3.,0.,0.])
    program=mod.Program(q,[q+[0,10,0,0,0,0,0]],[(-145.,200.)]*7,pose='test')
    monkeypatch.setattr(session.time,'monotonic',lambda:clock[0])
    def sleep(dt):
        clock[0]+=.04
        assert clock[0]<140.,'state machine failed to terminate after authorized home'
    monkeypatch.setattr(session.time,'sleep',sleep)
    monkeypatch.setattr(session,'homing_deadline',lambda _:nullcontext())
    monkeypatch.setattr(load_hold,'load_plan',lambda:dict(reference=program.points[0]))
    monkeypatch.setattr(reference_dose,'recipe',lambda _: (program.points[0].copy(),))
    events=[];sent=[]
    scope=NS(stage='official-free',pending=None,gravity=lambda q:np.zeros(6),authorize_official_frame=lambda *a:None)
    robot=NS(_support_measurement_only=True,_compensation_probe=scope,
        sft_home=NS(feedback=lambda:NS(refresh_disabled=lambda:(q.copy(),{'temperature_max':30.}))),
        config=NS(port='fake',joint_limits={j:(-145,200) for j in mod.JOINTS},gripper_mit_kp=12.,gripper_mit_kd=.05,gripper_mit_torque_limit=3.5),
        motors={j:NS(get_state=lambda:NS(torq=0.)) for j in mod.JOINTS})
    class Sender:
        def __init__(self,robot):pass
        def prepare(self,target,**kw):
            assert np.allclose(kw['kp'],mod.KP) and np.allclose(kw['kd'],mod.KD)
            assert np.all(kw['gravity']==0)
            self.target=target.copy()
        def send(self):q[:]=self.target;sent.append(q.copy())
        def reset(self):pass
    class Wire:
        def __init__(self,*a,**kw):self.seen=set(range(1,8));self.peak_ff={};self.last={};self.once=False
        def check(self):
            if software_fault and state['phase']=='support_sweep' and not self.once:
                self.once=True;raise CommandRejected('injected support stop')
        def close(self):pass
    monkeypatch.setattr(native_manual,'NativeManualSender',Sender)
    monkeypatch.setattr(official_basic,'OfficialWireAudit',Wire)
    original=ctl.OperatorMailbox.poll
    def poll(box,allowed):
        if state['phase']=='support_ready' and clock[0]-state['at']>1:
            with pytest.raises(ValueError):ctl.operator_command(tmp_path,'push')
            ctl.operator_command(tmp_path,'clear')
        if state['phase'] in ('support_completed','fault_hold') and clock[0]-state['at']>2:
            ctl.operator_command(tmp_path,'home')
        return original(box,allowed)
    monkeypatch.setattr(ctl.OperatorMailbox,'poll',poll)
    def emit(event,**fields):
        events.append((event,fields))
        if event=='manual_phase':state.update(phase=fields['phase'],at=clock[0])
    rows,result,_=session.run(robot,emit,tmp_path,free=True,support=program)
    assert result['contact_clearance_confirmed']
    assert result['complete'] is not software_fault
    assert bool(result['fault']) is software_fault
    assert result['mode']=='support-measurement' and result['passed'] is None
    assert not hasattr(robot,'_native_home_inhibited')
    assert all(r['lock_state']!='FOLLOW' for r in rows)
    assert sum(e=='operator_authorized_home_ready' for e,_ in events)==1
