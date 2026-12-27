"""Supervised following state machine: motion evidence and acknowledgement gates."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import handoff_probe as probe,dual_control


@pytest.mark.parametrize('mode',['follow','stuck','one_way','stationary','gripper'])
def test_follow_evidence_needs_bidirectional_arm_motion_and_actual_following(mode):
    base={r:[0.]*7 for r in ('leader','follower')};samples=[]
    for angle in ([0.,1.,2.] if mode=='one_way' else [0.,1.,2.,1.,0.]):
        q=np.zeros(7);q[6 if mode in ('gripper','gripper_follow','gripper_capture_race') else 2]=0. if mode=='stationary' else angle
        samples.append(dict(leader=q.tolist(),follower=(np.zeros(7) if mode=='stuck' else q).tolist()))
    assert probe.hand_follow_result(base,samples)['passed'] is (mode=='follow')


@pytest.mark.parametrize('mode',['good','delayed_popup','no_push','no_release','no_motion','too_far','gripper','hot','stuck','gripper_follow','gripper_capture_race'])
@pytest.mark.parametrize('zero_start',[False,True])
def test_supervised_orchestration_requires_push_and_release_before_return(tmp_path,monkeypatch,mode,zero_start):
    if mode in ('gripper_follow','gripper_capture_race') and not zero_start:
        with pytest.raises(ValueError):probe.plan(hand_guidance=True,gripper_guidance=True)
        return
    from evo_rlt.adapters.lerobot.rebot import dual_session,maintenance
    clock=[100.];stage=dict(phase=None,at=100.,hand_at=None,capture_at=None);seen=[]
    timer=NS(time=lambda:clock[0],monotonic=lambda:clock[0],sleep=lambda dt:clock.__setitem__(0,clock[0]+dt))
    monkeypatch.setattr(probe,'time',timer);monkeypatch.setattr(dual_control,'time',timer)
    monkeypatch.setattr(probe,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(probe,'read_profile',lambda *a,**k:{'controller':'test'})
    monkeypatch.setattr(probe,'qualify',lambda *a,**k:{'source':'synthetic'})
    monkeypatch.setattr(probe,'require_hardware_available',lambda *a:None)
    health={r:dict(blockers=[],samples=[{i:dict(position_deg=0.,temperature_c=25.,mode=0,flags=0) for i in range(1,8)}]) for r in ('leader','follower')}
    monkeypatch.setattr(maintenance,'preflight',lambda:health)
    class Mail:
        def __init__(self,directory):pass
        def status(self,phase,**fields):
            if phase!=stage['phase']:
                stage.update(phase=phase,at=clock[0])
            assert fields['automatic_only'] is False
        def poll(self,allowed):
            phase=stage['phase'];age=clock[0]-stage['at']
            if phase=='clearance_hold':return 'clear'
            if phase=='ready_hand' and mode!='no_push' and age>=.5:
                stage['hand_at']=clock[0];seen.append('push_ack');return 'push'
            if phase=='hand_follow' and mode not in ('no_release','no_motion','too_far','gripper','hot') and age>=(37. if mode=='delayed_popup' else 9.):
                seen.append('release_ack');return 'released'
            if phase=='captured_hold' and age>=5. and 'home' in allowed:
                seen.append('home_ack');return 'home'
            return None
    monkeypatch.setattr(probe,'OperatorMailbox',Mail)
    class Pair:
        def __init__(self,owners,output_dir):
            self.folder=output_dir;self.q={r:np.zeros(7) for r in ('leader','follower')}
            self.command={r:np.zeros(7) for r in self.q}
            self.mode='position';self.ready_at=0.;self.captured=False;self.hand_origin=None
        def open(self):self.folder.mkdir(parents=True)
        def request_stop(self):raise AssertionError('Unexpected stop request')
        def runtime_exchange(self,op,payloads=None):
            if op=='snapshot':
                if stage['hand_at'] is not None and self.mode=='manual' and not self.captured:
                    if self.hand_origin is None:self.hand_origin=self.q['leader'].copy()
                    age=max(0.,clock[0]-stage['hand_at']-(28. if mode=='delayed_popup' else 0.))
                    # Move two degrees, reverse one and a half degrees, then stop at a new pose.
                    angle=min(age/2.,2.) if age<=4. else max(.5,2.-(age-4.)/2.)
                    if mode=='too_far':angle=min(age,4.)
                    if mode=='no_motion':angle=0.
                    self.q['leader']=self.hand_origin.copy()
                    self.q['leader'][6 if mode in ('gripper','gripper_follow','gripper_capture_race') else 2]+=angle
                warm=55. if mode=='hot' and stage['hand_at'] is not None else 25.
                return {r:dict(physical=q.tolist(),commanded_physical=self.command[r].tolist(),sampled_monotonic=clock[0],limits=[[-180,270]]*7,
                    health={'temperature_max':warm},protective_hold=self.captured,hold_ready=self.captured,manual_ready=self.mode=='manual' and clock[0]>=self.ready_at,
                    position_ready=self.mode=='position' and clock[0]>=self.ready_at,runtime_mode=self.mode) for r,q in self.q.items()}
            if op=='prepare':
                self.pending=payloads
                if mode=='gripper_capture_race' and stage['hand_at'] is not None and self.q['leader'][6]>.2:
                    self.captured=True;seen.append('owner_tick_captured')
                return {r:{'prepared':p['epoch']} for r,p in payloads.items()}
            if op=='capture_hold':self.captured=True;stage['capture_at']=clock[0];return {}
            if op=='authorize_home':assert self.captured and 'home_ack' in seen;return {}
            if op=='commit':
                if mode=='gripper_capture_race' and self.captured:
                    return {r:dict(committed=p['epoch'],applied_monotonic=clock[0]) for r,p in self.pending.items()}
                new=self.pending['leader']['mode']
                if new!=self.mode:
                    if new=='position':assert 'release_ack' in seen
                    self.ready_at=clock[0]+(16. if new=='manual' else 4.);self.mode=new
                for r,p in self.pending.items():
                    if self.mode=='manual' and r=='follower' and stage['hand_at'] is not None:
                        assert 'push_ack' in seen 
                        if mode in ('gripper_follow','gripper_capture_race'):
                            assert p['physical'][6]==pytest.approx(self.q['leader'][6])
                            if p['physical'][6]>.2:seen.append('gripper_target_sent')
                        else:assert p['physical'][6]==pytest.approx(self.command[r][6])
                    self.command[r]=np.asarray(p['physical']).copy()
                    if p['mode']=='position' and not (mode=='stuck' and self.mode=='manual' and r=='follower'):
                        self.q[r]=self.command[r].copy()
                return {r:dict(committed=p['epoch'],applied_monotonic=clock[0]) for r,p in payloads.items()}
            raise AssertionError(op)
        def close(self):
            assert 'release_ack' in seen or 'home_ack' in seen
            for r in self.q:
                (self.folder/(r+'.jsonl')).write_text(json.dumps(dict(event='home_verified',reason='shutdown',result={'zero_verified':True})))
    monkeypatch.setattr(dual_session,'DualArmSession',Pair)
    if zero_start:
        from evo_rlt.adapters.lerobot.rebot import reference_dose
        def no_lift(*args):raise AssertionError('Zero-start must not use the raised approach recipe')
        monkeypatch.setattr(reference_dose,'recipe',no_lift)
    result=probe.execute(tmp_path/'result',tmp_path/'runs/rebot_gravity_manual/source',hand_guidance=True,thermal_capture=55.,start_at_zero=zero_start,
        free_range=mode in ('gripper_follow','gripper_capture_race'),gripper_guidance=mode in ('gripper_follow','gripper_capture_race'))
    assert result['acceptance_passed'] is (mode in ('good','delayed_popup'))
    assert result['final_all_disabled'] and all(result['shutdown_home_verified'].values())
    if mode in ('no_push','no_release','no_motion','too_far','gripper','hot'):
        assert 'home_ack' in seen and not result['automatic_switch_passed']
    if mode in ('good','delayed_popup'):
        assert result['release_acknowledged'] and result['release_hold']['passed']
        assert result['hand_follow']['bidirectional_joints'][2]
    if mode=='gripper_capture_race':
        assert 'owner_tick_captured' in seen and 'home_ack' in seen
        assert not result['acceptance_passed']
    if mode=='stuck':assert not result['hand_follow']['passed']
    if mode=='gripper_follow':
        assert 'gripper_target_sent' in seen and result['release_acknowledged']
        assert result['release_hold']['passed']
    if zero_start:
        rows=[json.loads(x) for x in (tmp_path/'result/events.jsonl').read_text().splitlines()]
        assert any(x['event']=='zero_start_verified' for x in rows)
        assert not any(x['event']=='policy_target' for x in rows)
        assert not any(x.get('phase') in ('approach','clearance_hold') for x in rows)
    if mode=='delayed_popup':
        rows=[json.loads(x) for x in (tmp_path/'result/events.jsonl').read_text().splitlines()]
        onset=next(x for x in rows if x['event']=='hand_motion_started')
        assert onset['readiness_wait_s']>=28. and result['motion_started']


@pytest.mark.parametrize('cycles,hand',[(2,True),(1,1)])
def test_hand_guidance_cannot_be_combined_with_repeat_or_nonboolean(cycles,hand):
    with pytest.raises(ValueError):probe.plan(cycles,55.,hand)


def test_hand_follow_guard_rejects_common_limit_before_clipping():
    base={r:[0.]*7 for r in ('leader','follower')}
    control=NS(manual_input_offset=np.zeros(7),last_target=np.zeros(7),limits=np.array([[0,90]]*7))
    snapshots={'leader':{'physical':[0.,-.1,0.,0.,0.,0.,0.]}}
    assert 'joint limit' in probe.hand_follow_guard(base,snapshots,control)


def test_motion_clock_does_not_start_on_popup_delivery_or_encoder_chatter():
    timing=probe.HandFollowTiming(10.,[0.]*7)
    for t in (10.,20.,38.,49.):
        assert timing.check(t,[.022]*7) is None and timing.motion_started is None
    assert timing.check(49.5,[0.,0.,.3,0.,0.,0.,0.]) is None
    assert timing.motion_started==49.5
    assert timing.check(109.4,[0.]*7) is None
    assert timing.check(109.5,[0.]*7) is not None


def test_no_motion_cannot_keep_enabled_wait_unbounded():
    timing=probe.HandFollowTiming(10.,[0.]*7)
    assert timing.check(100.,[0.]*7) is not None
    assert timing.motion_started is None


def test_hand_timing_budget_is_separate_from_automatic_probe_guards(monkeypatch):
    from tests.rebot.test_handoff_probe import scoped_runtime
    automatic=probe.plan();hand=probe.plan(hand_guidance=True,thermal_capture=55.)
    assert automatic['total_time_limit_seconds']==85. and automatic['owner_scope_limit_seconds']==100.
    assert hand['total_time_limit_seconds']==225. and hand['owner_scope_limit_seconds']==240.
    assert hand['thermal_capture_c']==55. and hand['hand_follow_excursion_deg']==[3.]*6
    rt,state,clock=scoped_runtime(monkeypatch,role='follower')
    scope=probe.HandoffScope(rt.robot,'follower');scope.bind(hand_guidance=True)
    assert scope.deadline==clock[0]+240.
    with pytest.raises(probe.CommandRejected):scope.bind(hand_guidance=True)
    other=probe.HandoffScope(rt.robot,'follower')
    with pytest.raises(ValueError):other.bind(hand_guidance=1)


def test_zero_start_preserves_home_and_uses_a_shorter_explicit_budget(monkeypatch):
    from tests.rebot.test_handoff_probe import scoped_runtime
    spec=probe.plan(hand_guidance=True,start_at_zero=True)
    assert spec['reference_deg']==[0.]*7 and spec['approach_seconds']==0.
    assert spec['total_time_limit_seconds']==190. and spec['owner_scope_limit_seconds']==205.
    assert spec['zero_start_path_confirmation_required'] and not spec['visual_clearance_required']
    rt,state,clock=scoped_runtime(monkeypatch,role='follower')
    scope=probe.HandoffScope(rt.robot,'follower');scope.bind(hand_guidance=True,start_at_zero=True)
    assert scope.deadline==clock[0]+205.
    with pytest.raises(ValueError):probe.plan(start_at_zero=True)
    with pytest.raises(ValueError):probe.plan(hand_guidance=True,start_at_zero=1)
    with pytest.raises(ValueError,match='normal verified native'):
        probe.execute(None,None,hand_guidance=True,start_at_zero=True,accept_current_zero_once=True)


@pytest.mark.parametrize('limit,angle,allowed',[(3.,4.,False),(12.,9.,True),(12.,12.,True),(12.,12.01,False)])
def test_expanded_elbow_range_only_changes_elbow(limit,angle,allowed):
    base={r:[0.]*7 for r in ('leader','follower')}
    control=NS(manual_input_offset=np.zeros(7),last_target=np.zeros(7),limits=np.array([[-180,270]]*7))
    snapshots={'leader':{'physical':[0.,0.,angle,0.,0.,0.,0.]}}
    assert (probe.hand_follow_guard(base,snapshots,control,limit) is None) is allowed
    snapshots['leader']['physical']=[0.,4.,0.,0.,0.,0.,0.]
    assert probe.hand_follow_guard(base,snapshots,control,limit) is not None


def test_expanded_elbow_plan_keeps_other_guards_and_rejects_unscoped_expansion():
    a=probe.plan(hand_guidance=True,start_at_zero=True)
    b=probe.plan(hand_guidance=True,start_at_zero=True,elbow_excursion=12.)
    assert b['hand_follow_excursion_deg']==[3.,3.,12.,3.,3.,3.]
    assert {k:v for k,v in a.items() if k!='hand_follow_excursion_deg'}=={k:v for k,v in b.items() if k!='hand_follow_excursion_deg'}
    for kwargs in ({'elbow_excursion':12.},{'hand_guidance':True,'elbow_excursion':12.},{'hand_guidance':True,'start_at_zero':True,'elbow_excursion':13.}):
        with pytest.raises(ValueError):probe.plan(**kwargs)


def test_extended_readiness_accepts_late_operator_but_motion_and_total_remain_bounded():
    timing=probe.HandFollowTiming(0.,[0.]*7)
    assert timing.check(70.,[.022]*7) is None
    assert timing.motion_started is None
    assert timing.check(80.,[0.,0.,0.,.3,0.,0.,0.]) is None
    assert timing.check(139.9,[0.]*7) is None
    assert '60-second' in timing.check(140.,[0.]*7)
    spec=probe.plan(hand_guidance=True,start_at_zero=True)
    assert spec['hand_readiness_wait_seconds']==90.
    assert spec['hand_follow_max_seconds']==60.
    assert spec['total_time_limit_seconds']>=18.+90.+60.+2.+4.+3.
    assert spec['thermal_capture_c']==65. and spec['start_max_temperature_c']==65. and spec['start_exclusive']
