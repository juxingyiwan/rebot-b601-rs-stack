"""Packet-scoped commissioning and acknowledged soft-stop recovery, no CAN."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import handoff_probe as probe,dual_control,guidance_leader
from evo_rlt.adapters.lerobot.rebot import access
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_formal_guidance import runtime,enter,parameters
from tests.rebot.test_leader import FakeNativeSender,native_config
from tests.rebot.test_control import plant


@pytest.mark.parametrize('bad',[[0.]*6,[float('nan')]*7,[6.,0,0,0,0,0,0],[0,0,0,0,0,0,1.]])
def test_current_zero_exception_rejects_unverified_pose(bad):
    from evo_rlt.adapters.lerobot.rebot.lifecycle import check_existing_zero
    with pytest.raises(CommandRejected):check_existing_zero(bad)


def test_current_zero_exception_is_not_available_to_formal_runtime():
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    with pytest.raises(ValueError,match='commissioning'):
        make_follower(None,accept_current_zero_once=True)


@pytest.mark.parametrize('drift',[0.,.3])
def test_current_zero_observation_never_commands_motion(monkeypatch,drift):
    from evo_rlt.adapters.lerobot.rebot import lifecycle
    clock=[0.];events=[];count=[0]
    monkeypatch.setattr(lifecycle,'time',NS(monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt)))
    def read():
        count[0]+=1
        return np.array([drift if count[0]>1 else 0.]+[0.]*6),{}
    life=NS(feedback=lambda:NS(refresh_disabled=read),emit=lambda event,**kw:events.append(event))
    if drift:
        with pytest.raises(CommandRejected,match='stationary'):lifecycle.accept_verified_startup_zero(life,'probe')
        assert events==[]
    else:
        lifecycle.accept_verified_startup_zero(life,'probe')
        assert clock[0]>=.25 and events==['startup_zero_accepted']


class ScopedSender(FakeNativeSender):
    def prepare(self,physical,**p):
        super().prepare(physical,**p)
        self.robot._handoff_probe.validate_prepared(physical,p['kp'],p['kd'],p['gravity'],0.)
    def send(self):
        with self.robot._handoff_probe.command(dual_control.physical_to_action(self.prepared[0])):
            super().send()


def scoped_runtime(monkeypatch,role='leader'):
    clock=[1.]
    timer=NS(monotonic=lambda:clock[0],time=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt))
    for module in (probe,dual_control,guidance_leader):monkeypatch.setattr(module,'time',timer)
    robot,state=plant();native_config(robot);robot.config.cameras={}
    state['temperature']=25.
    robot.sft_home.feedback=lambda:NS(refresh_disabled=lambda:(state['physical'].copy(),{'temperature_max':state['temperature']}))
    # Model construction is audited elsewhere; this plant has zero gravity.
    from evo_rlt.adapters.lerobot.rebot import compensation_probe
    monkeypatch.setattr(compensation_probe,'CompensationProbeScope',lambda *a,**k:NS(gravity=lambda q:np.zeros(6)))
    scope=robot._handoff_probe=probe.HandoffScope(robot,role);scope.bind()
    original=robot.send_action
    def send(action):
        with scope.command(action):return original(action)
    robot.send_action=send
    for name,motor in robot.motors.items():
        old=motor.send_mit
        def motor_send(*args,name=name,old=old):
            scope.motor_command(name,'send_mit',args,{})
            return old(*args)
        motor.send_mit=motor_send
    rt=(probe.ProbeLeader(robot,role,trial=parameters(),gravity=lambda q:np.zeros(6),sender_factory=ScopedSender)
        if role=='leader' else probe.ProbeFollower(robot,role))
    return rt,state,clock


def test_scoped_native_position_manual_and_release_consume_exact_frames(monkeypatch):
    rt,state,clock=scoped_runtime(monkeypatch)
    rt.tick();assert rt.robot._handoff_probe.pending is None
    enter(rt,clock)
    rt.prepare(epoch=2,physical=[0.]*7,mode='position');rt.commit(epoch=2)
    for _ in range(205):clock[0]+=.02;rt.tick()
    assert rt.snapshot()['position_ready']
    assert rt.robot._handoff_probe.pending is None
    assert state['calls'][-1][0]=='position'


def test_capture_remains_responsive_and_requires_fresh_settled_home_ack(monkeypatch):
    rt,state,clock=scoped_runtime(monkeypatch);enter(rt,clock)
    state['temperature']=65.;clock[0]+=.02;rt.tick()
    assert rt.fault and rt.snapshot()['protective_hold']
    with pytest.raises(CommandRejected,match='settle'):rt.authorize_home()
    with pytest.raises(CommandRejected,match='captured'):
        rt.prepare(epoch=2,physical=[0.]*7,mode='manual')
    for _ in range(155):clock[0]+=.02;rt.tick()
    assert rt.snapshot()['hold_ready']
    rt.authorize_home();rt.prepare_shutdown()
    assert not hasattr(rt.robot,'_native_home_inhibited')
    assert rt.robot._handoff_probe.pending is None


@pytest.mark.parametrize('change',['stiffness','low_damping','feedforward','outside','gripper','raw_packet'])
def test_scope_rejects_changed_parameters_or_unprepared_packets(monkeypatch,change):
    rt,_,_=scoped_runtime(monkeypatch);scope=rt.robot._handoff_probe
    q=np.zeros(7);ff=np.zeros(6);kp=np.array(KP);kd=np.array(KD)
    if change=='stiffness':kp[1]=15.
    elif change=='low_damping':kd[3]=2.5
    elif change=='feedforward':ff[1]=37.
    elif change=='outside':q[0]=50.
    elif change=='gripper':q[6]=50.
    with pytest.raises(CommandRejected):
        if change=='raw_packet':scope.motor_command('shoulder_pan','send_mit',(0.,0.,50.,3.,0.),{})
        else:scope.authorize(q,ff,kp,kd)


def test_follower_scope_never_admits_gravity_or_reduced_damping(monkeypatch):
    rt,_,_=scoped_runtime(monkeypatch,role='follower')
    rt.tick()
    with pytest.raises(CommandRejected,match='Follower'):
        rt.robot._handoff_probe.authorize(np.zeros(7),np.ones(6),np.array(KP),np.array(KD))


def test_unacknowledged_capture_does_not_turn_shutdown_into_home(monkeypatch):
    rt,_,clock=runtime(monkeypatch);enter(rt,clock)
    rt.capture_hold()
    for _ in range(155):clock[0]+=.02;rt.tick()
    rt.prepare_shutdown()
    assert rt.robot._native_home_inhibited


def test_trial_permissions_do_not_unlock_production(monkeypatch):
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=True,
        native_position_probe_allowed=True,native_compensation_probe_allowed=True))
    access.require_hardware_available('handoff_probe')
    with pytest.raises(RuntimeError):access.require_hardware_available('runtime')
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=False,
        native_position_probe_allowed=True,native_compensation_probe_allowed=False))
    with pytest.raises(RuntimeError):access.require_hardware_available('handoff_probe')


def test_start_temperature_is_pre_enable_not_a_warm_mode_switch_limit(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot.manual_control import check_start_temperature_value
    check_start_temperature_value(64.99)
    for bad in (65.,float('nan'),float('inf')):
        with pytest.raises(CommandRejected):check_start_temperature_value(bad)
    rt,state,clock=runtime(monkeypatch)
    state['temperature']=48.
    enter(rt,clock)
    assert rt.ready and rt.fault is None
    state['temperature']=65.;clock[0]+=.02;rt.tick()
    assert rt.snapshot()['protective_hold']


def test_temperature_limit_cannot_be_increased_and_is_checked_before_enable():
    import inspect
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    with pytest.raises(ValueError):make_follower(None,startup_temperature_limit_c=41.)
    source=inspect.getsource(make_follower)
    assert source.index('check_start_temperature_value(health')<source.index('life.enable_authorized = True')


@pytest.mark.parametrize('cycles,drift,delay,warm,completed,passed,thermal',[
    (1,0.,0.,25.,1,True,53.),(2,0.,0.,25.,2,True,53.),
    (2,.6,0.,25.,2,False,53.),(2,1.2,0.,25.,1,False,53.),
    (2,0.,2.,25.,1,False,53.),(2,0.,0.,49.,1,False,53.),
    (2,0.,0.,49.,2,True,55.),(1,0.,0.,53.5,0,False,53.),
    (1,0.,0.,53.5,1,True,55.),(1,0.,0.,55.,0,False,55.)])
def test_automatic_orchestration_waits_for_visual_clearance_then_records_both_poses(tmp_path,monkeypatch,cycles,drift,delay,warm,completed,passed,thermal):
    import json
    from evo_rlt.adapters.lerobot.rebot import dual_session,maintenance
    clock=[100.];seen=[]
    timer=NS(time=lambda:clock[0],monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt))
    monkeypatch.setattr(probe,'time',timer);monkeypatch.setattr(dual_control,'time',timer)
    monkeypatch.setattr(probe,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(probe,'read_profile',lambda *a,**k:{'controller':'test'})
    monkeypatch.setattr(probe,'qualify',lambda *a,**k:{'source':'synthetic'})
    monkeypatch.setattr(probe,'require_hardware_available',lambda *a:None)
    # read_only_health returns integer CAN IDs in memory; JSON artifacts turn
    # them into strings only during serialization, after this startup gate.
    report={r:dict(blockers=[],samples=[{i:dict(position_deg=0.,temperature_c=25.,mode=0,flags=0)
                        for i in range(1,8)}]) for r in ('leader','follower')}
    monkeypatch.setattr(maintenance,'preflight',lambda:report)
    class Mail:
        def __init__(self,directory):self.phase=None
        def status(self,phase,**fields):self.phase=phase
        def poll(self,allowed):
            if self.phase=='captured_hold' and 'home' in allowed:return 'home'
            if self.phase=='clearance_hold':
                assert 'clear' in allowed
                clock[0]+=delay
                seen.append('visual_ack');return 'clear'
            return None
    monkeypatch.setattr(probe,'OperatorMailbox',Mail)
    class Pair:
        def __init__(self,owners,output_dir):
            self.folder=output_dir;self.q={r:np.zeros(7) for r in ('leader','follower')}
            self.command={r:np.zeros(7) for r in self.q}
            self.mode='position';self.ready_at=0.;self.releases=0;self.captured=False
        def open(self):self.folder.mkdir(parents=True)
        def request_stop(self):raise AssertionError('Unexpected stop')
        def runtime_exchange(self,op,payloads=None):
            if op=='snapshot':
                return {r:dict(physical=q.tolist(),commanded_physical=self.command[r].tolist(),sampled_monotonic=clock[0],limits=[[-180,270]]*7,
                    health={'temperature_max':warm if self.releases else 25.},hold_ready=self.captured,manual_ready=self.mode=='manual' and clock[0]>=self.ready_at,
                    position_ready=self.mode=='position' and clock[0]>=self.ready_at,
                    runtime_mode=self.mode) for r,q in self.q.items()}
            if op=='prepare':self.pending=payloads;return {r:{'prepared':p['epoch']} for r,p in payloads.items()}
            if op=='capture_hold':self.captured=True;return {r:{'captured':True} for r in self.q}
            if op=='authorize_home':assert self.captured;return {}
            if op=='commit':
                new=self.pending['leader']['mode']
                if new!=self.mode:
                    if new=='manual':assert 'visual_ack' in seen
                    else:self.releases+=1
                    seen.append(new);self.ready_at=clock[0]+(16. if new=='manual' else 4.)
                    self.mode=new
                for r,p in self.pending.items():
                    self.command[r]=np.asarray(p['physical']).copy()
                    if p['mode']=='position':
                        self.q[r]=self.command[r].copy();self.q[r][2]+=self.releases*drift
                return {r:dict(committed=p['epoch'],applied_monotonic=clock[0]) for r,p in payloads.items()}
            raise AssertionError(op)
        def close(self):
            for r in self.q:
                (self.folder/(r+'.jsonl')).write_text(json.dumps(dict(event='home_verified',reason='shutdown',result={'zero_verified':True})))
    monkeypatch.setattr(dual_session,'DualArmSession',Pair)
    directory=tmp_path/'result'
    result=probe.execute(directory,tmp_path/'runs/rebot_gravity_manual/source',cycles=cycles,thermal_capture=thermal)
    assert result['acceptance_passed'] is passed
    assert result['completed_cycles']==completed and result['requested_cycles']==cycles
    assert result['final_all_disabled'] and all(result['shutdown_home_verified'].values())
    assert seen==['visual_ack']+['manual','position']*max(completed,1)
    if cycles==2 and drift==.6:
        assert result['cycle_results'][0]['passed'] and not result['cycle_results'][1]['passed']
        assert result['cycle_results'][1]['roles']['leader']['peak_absolute_shift_deg'][2]==pytest.approx(1.2)
    rows=[json.loads(s) for s in (directory/'events.jsonl').read_text().splitlines()]
    samples=[r for r in rows if r['event']=='handoff_sample']
    assert any(r['phase']=='clearance_hold' for r in samples)
    assert all(set(r['physical_deg'])=={'leader','follower'} for r in samples)
    assert sum(r['event']=='stationary_pose_baseline' for r in rows)==1
    assert max(r['elapsed_s'] for r in samples)<85.


@pytest.mark.parametrize('cycles',[0,3,True,1.5])
def test_invalid_repeat_count_rejected_before_hardware_access(cycles):
    with pytest.raises(ValueError):probe.plan(cycles)


@pytest.mark.parametrize('elapsed,temp,allowed',[(60.,60.,True),(60.5,60.,False),(60.,61.,False),(float('nan'),60.,False)])
def test_repeat_admission_preserves_time_and_thermal_margin(elapsed,temp,allowed):
    assert (probe.repeat_admission(elapsed,temp,1.) is None) is allowed


@pytest.mark.parametrize('thermal',[52.,54.,56.,66.,True,float('nan')])
def test_thermal_override_rejects_unapproved_values(thermal):
    with pytest.raises(ValueError):probe.plan(2,thermal)


def test_explicit_55_keeps_four_degree_repeat_margin_and_all_other_guards():
    default=probe.plan(2);selected=probe.plan(2,55.)
    assert default['thermal_capture_c']==65. and selected['thermal_capture_c']==55.
    assert selected['repeat_start_temperature_below_c']==51.
    assert probe.repeat_admission(60.,50.,1.,55.) is None
    assert probe.repeat_admission(60.,51.,1.,55.) is not None
    assert probe.repeat_admission(60.5,48.,1.,55.) is not None
    for key in default.keys()-{'thermal_capture_c','repeat_start_temperature_below_c'}:
        assert selected[key]==default[key]


@pytest.mark.parametrize('shift,passed',[(0.,True),(.8,True),(1.1,False),(4.98,False)])
def test_stationary_acceptance_rejects_common_pose_drop_even_if_arms_align(shift,passed):
    baseline={r:[0.]*7 for r in ('leader','follower')}
    final={r:[0.,0.,-shift,0.,0.,0.,0.] for r in baseline}
    assert probe.stationary_pose_result(baseline,[final,final])['passed'] is passed


def test_stationary_acceptance_requires_both_baseline_and_settled_evidence():
    assert not probe.stationary_pose_result(None,[])['passed']
    baseline={r:[0.]*7 for r in ('leader','follower')}
    assert not probe.stationary_pose_result(baseline,[baseline])['passed']
