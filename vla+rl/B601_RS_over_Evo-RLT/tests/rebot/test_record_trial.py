"""Empty real-recorder trial: permission boundary, capture and terminal handoff."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import record_trial as trial
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected


@pytest.mark.parametrize('seconds',[True,0,29.9,60.1,float('nan'),float('inf'),'60'])
def test_bad_trial_duration_cannot_acquire_a_controller(seconds):
    with pytest.raises(ValueError):trial.trial_limits(seconds)


def test_record_trial_permission_does_not_unlock_production(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot import access
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=True,native_position_probe_allowed=True,native_compensation_probe_allowed=True))
    access.require_hardware_available('recording_trial')
    with pytest.raises(RuntimeError,match='inhibited'):access.require_hardware_available()
    monkeypatch.setattr(access,'execution_status',lambda:dict(inhibited=True,native_position_probe_allowed=True))
    with pytest.raises(RuntimeError,match='commissioning'):access.require_hardware_available('recording_trial')


def test_trial_scope_is_shorter_and_rejects_missing_empty_jaw_contract(monkeypatch):
    scope=object.__new__(trial.RecordingTrialScope)
    calls=[]
    monkeypatch.setattr(trial.HandoffScope,'bind',lambda self,**kw:calls.append(kw))
    monkeypatch.setattr(trial.time,'monotonic',lambda:100.)
    with pytest.raises(CommandRejected):scope.bind(hand_guidance=True)
    scope.bind(hand_guidance=True,start_at_zero=True,free_range=True,gripper_guidance=True)
    assert scope.deadline==190. and len(calls)==1


def test_software_fault_waits_for_operator_capture_before_shared_stop():
    order=[];session=NS(ready=True,request_stop=lambda:order.append('stop'))
    control=trial.TrialControl(session,on_fault=lambda why:order.append('capture-and-confirm'))
    with pytest.raises(CommandRejected):control._guarded(lambda:(_ for _ in ()).throw(CommandRejected('speed')))
    assert order==['capture-and-confirm','stop']


def test_disconnected_confirmation_still_requests_paired_stop():
    order=[];session=NS(ready=True,request_stop=lambda:order.append('stop'))
    def fail(why):raise EOFError('terminal disconnected')
    control=trial.TrialControl(session,on_fault=fail)
    with pytest.raises(EOFError):control._guarded(lambda:(_ for _ in ()).throw(CommandRejected('speed')))
    assert order==['stop']


@pytest.mark.parametrize('hot_role',['leader','follower'])
def test_trial_temperature_guard_uses_both_arms(monkeypatch,hot_role):
    from evo_rlt.adapters.lerobot.rebot import dual_control
    from evo_rlt.adapters.lerobot.rebot.lifecycle import ThermalReturnRequired
    monkeypatch.setattr(dual_control.time,'monotonic',lambda:10.)
    rows={r:dict(health=dict(temperature_max=65. if r==hot_role else 35.),
        physical=[0.]*7,sampled_monotonic=10.) for r in ('leader','follower')}
    session=NS(runtime_exchange=lambda op:rows)
    with pytest.raises(ThermalReturnRequired,match='65 C'):trial.TrialControl(session)._snapshots()


@pytest.mark.parametrize('health',[{},dict(temperature_max=float('nan'))])
def test_trial_missing_or_nonfinite_temperature_fails_closed(monkeypatch,health):
    from evo_rlt.adapters.lerobot.rebot.dual_control import DualRebotControl
    monkeypatch.setattr(DualRebotControl,'_snapshots',lambda self:{'leader':dict(health=health)})
    with pytest.raises(CommandRejected,match='temperature'):trial.TrialControl(NS())._snapshots()


def test_capture_keeps_owners_heartbeating_and_cannot_home_before_enter(tmp_path,monkeypatch):
    operations=[]
    def exchange(op,payload=None):
        operations.append(op)
        if op=='snapshot':return {'leader':{'hold_ready':True},'follower':{}}
        return {}
    session=NS(ready=True,closed=False,runtime_exchange=exchange)
    pair=trial.TrialController([],{},tmp_path,manual_enabled=True);pair.session=session;pair.control=NS()
    def confirm(message,heartbeat=None):
        assert 'authorize_home' not in operations
        assert heartbeat is not None
        heartbeat();operations.append('fresh-enter')
    monkeypatch.setattr(trial,'confirm_enter',confirm)
    pair.capture_for_home('operator ended')
    assert operations.index('capture_hold')<operations.index('fresh-enter')<operations.index('authorize_home')
    before=list(operations);pair.capture_for_home();assert operations==before
    pair.command_journal.close()


def test_confirm_discards_queued_keys_and_space_cannot_acknowledge_home(monkeypatch):
    calls=[];data=iter([b' ',b'\n'])
    monkeypatch.setattr(trial,'terminal_fd',lambda:9)
    monkeypatch.setattr(trial.termios,'tcflush',lambda fd,what:calls.append('discard-queued-input'))
    monkeypatch.setattr(trial.select,'select',lambda *args:([9],[],[]))
    monkeypatch.setattr(trial.os,'read',lambda *args:next(data))
    trial.confirm_enter('hands off',heartbeat=lambda:calls.append('heartbeat'))
    assert calls==['discard-queued-input','heartbeat','heartbeat']


def test_plan_has_no_rl_replay_and_execute_requires_explicit_empty_ack(capsys):
    from evo_rlt.cli.rebot_record_trial import main
    assert main([])==0
    plan=json.loads(capsys.readouterr().out)
    assert plan['native_recorder'] and plan['episode_count']==1
    assert plan['start_with_teleop'] is plan['online_replay'] is plan['rl_enabled'] is False
    assert plan['training_eligible'] is False
    with pytest.raises(SystemExit):main(['--execute','--supported'])


def trial_plant(spec,emit,stop):
    from tests.rebot.test_session import record_plant
    robot=record_plant(spec,emit);connect=robot.connect
    def with_temperature():
        connect();monitor=robot.sft_home.feedback();refresh=monitor.refresh_disabled
        def feedback():
            q,_=refresh();return q,dict(temperature_max=25.)
        monitor.refresh_disabled=feedback
    robot.connect=with_temperature
    return robot


def test_actual_trial_session_uses_native_proxies_and_parks_both_after_switches(tmp_path,monkeypatch):
    from evo_rlt.adapters.lerobot.rebot.config import RebotFollowerConfig,RebotLeaderConfig
    from evo_rlt.adapters.lerobot.rebot.dual_session import DualArmSession
    from evo_rlt.adapters.lerobot.rebot.dual_control import physical_to_action
    from evo_rlt.adapters.lerobot.rebot import guidance_profile
    from tests.rebot.test_control import runtime_factory
    from tests.rebot.test_session import check_traces
    monkeypatch.setattr(Path,'home',classmethod(lambda cls:tmp_path/'home'))
    monkeypatch.setattr(trial,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(trial,'registration',lambda r:dict(interface='can0' if r=='follower' else 'can1'))
    monkeypatch.setattr(trial,'owner_factory',trial_plant)
    monkeypatch.setattr(trial,'runtime_factory',runtime_factory)
    monkeypatch.setattr(trial,'require_hardware_available',lambda op:None)
    monkeypatch.setattr(trial,'confirm_enter',lambda *a,**kw:None)
    monkeypatch.setattr(guidance_profile,'read_profile',lambda path:{})
    monkeypatch.setattr(guidance_profile,'qualify',lambda data:dict(source=data['calibration_run']))
    obj=trial.TrialSession(RebotFollowerConfig(),RebotLeaderConfig(),calibration_run=tmp_path/'runs/rebot_gravity_manual/1',output_dir=tmp_path/'trace')
    pair=obj.controller;pair.session_factory=partial(DualArmSession,project=tmp_path/'project')
    # Capture ordering itself is checked above; simulated base owners lack the
    # real deflection capture frame and only exercise native recorder wiring.
    monkeypatch.setattr(pair,'capture_for_home',lambda *a,**kw:None)
    pair.control_factory=partial(trial.TrialControl,max_speed_deg_s=12.,on_fault=pair.capture_for_home)
    try:
        obj.prepare();assert not pair.connected
        obj.enter_episode();pair.send_policy(physical_to_action(np.zeros(7)))
        pair.set_manual(True);pair.send(pair.action());pair.set_manual(False)
        pair.send_policy(physical_to_action(np.zeros(7)))
        obj.exit_episode();assert not pair.connected
        check_traces(pair,2)
    finally:obj.close()


def test_displaced_disabled_base_homes_before_calibration_probe_starts(tmp_path,monkeypatch):
    from evo_rlt.cli import rebot_record_trial as cli
    from evo_rlt.adapters.lerobot.rebot import maintenance,manual_control
    state={'base_deg':4.4715};order=[]
    source=tmp_path/'calibration';source.mkdir()
    (source/'status.json').write_text(json.dumps(dict(phase='ready_free',token='fresh',allowed_actions=['home'])))
    def preflight():
        order.append('disabled-check')
        return {r:dict(blockers=[],samples=[{1:dict(temperature_c=30.,position_deg=state['base_deg'])}]) for r in ('leader','follower')}
    def home(path):
        order.append('native-home');state['base_deg']=.5
        return dict(status='complete',runtime_controller_created=False)
    class Child:
        returncode=0
        def __init__(self,argv,**kw):
            assert state['base_deg']<2.,'Probe must never see the displaced 4.47deg parked pose'
            order.append('probe-start');self.polls=0
            kw['stdout'].write('MANUAL_RUN '+str(source)+'\n');kw['stdout'].flush()
        def poll(self):self.polls+=1;return None if self.polls==1 else 0
    monkeypatch.setattr(maintenance,'preflight',preflight)
    monkeypatch.setattr(maintenance,'native_home',home)
    monkeypatch.setattr(cli.subprocess,'Popen',Child)
    monkeypatch.setattr(cli.time,'sleep',lambda n:None)
    monkeypatch.setattr(manual_control,'operator_command',lambda path,action:order.append('confirmed-auto-home'))
    monkeypatch.setattr(cli,'qualify_source',lambda path:'runs/rebot_gravity_manual/qualified')
    assert cli.automatic_calibration(tmp_path)=='runs/rebot_gravity_manual/qualified'
    assert order==['disabled-check','native-home','disabled-check','probe-start','confirmed-auto-home']
    assert json.loads((tmp_path/'calibration_prehome_summary.json').read_text())['status']=='complete'


def test_failed_native_prehome_cannot_start_calibration(tmp_path,monkeypatch):
    from evo_rlt.cli import rebot_record_trial as cli
    from evo_rlt.adapters.lerobot.rebot import maintenance
    monkeypatch.setattr(maintenance,'preflight',lambda:{'leader':dict(blockers=[],samples=[{1:dict(temperature_c=30.)}])})
    def fail(path):raise RuntimeError('home not verified')
    monkeypatch.setattr(maintenance,'native_home',fail)
    monkeypatch.setattr(cli.subprocess,'Popen',lambda *a,**kw:pytest.fail('Unverified home cannot launch calibration'))
    with pytest.raises(RuntimeError,match='home not verified'):cli.automatic_calibration(tmp_path)


def test_passed_calibration_cools_without_identification_or_motor_start(tmp_path,monkeypatch):
    from evo_rlt.cli import rebot_record_trial as cli
    from evo_rlt.adapters.lerobot.rebot import maintenance
    temps=iter([62.,61.,60.]);qualified=[];sleeps=[]
    def preflight():
        return {'leader':dict(blockers=[],samples=[{3:dict(temperature_c=next(temps))}]),
            'follower':dict(blockers=[],samples=[{3:dict(temperature_c=33.)}])}
    monkeypatch.setattr(maintenance,'preflight',preflight)
    monkeypatch.setattr(cli,'qualify_source',lambda source:qualified.append(str(source)))
    monkeypatch.setattr(cli.time,'sleep',lambda seconds:sleeps.append(seconds))
    monkeypatch.setattr(cli.subprocess,'Popen',lambda *a,**kw:pytest.fail('Cooling cannot launch calibration or a motor process'))
    cli.wait_for_recording_cool('runs/rebot_gravity_manual/passed')
    assert len(qualified)==2 and sleeps==[20.,20.]


def test_recording_cool_wait_rejects_disabled_preflight_blocker(monkeypatch):
    from evo_rlt.cli import rebot_record_trial as cli
    from evo_rlt.adapters.lerobot.rebot import maintenance
    monkeypatch.setattr(cli,'qualify_source',lambda source:None)
    monkeypatch.setattr(maintenance,'preflight',lambda:{'leader':dict(blockers=['unexpected enabled mode'])})
    with pytest.raises(RuntimeError,match='preflight'):cli.wait_for_recording_cool('runs/rebot_gravity_manual/passed')


def test_last_failed_attempt_does_not_hide_an_older_valid_calibration(tmp_path,monkeypatch,capsys):
    from evo_rlt.cli import rebot_record_trial as cli
    parent=tmp_path/'runs/rebot_gravity_manual';(parent/'1').mkdir(parents=True);(parent/'2').mkdir()
    monkeypatch.setattr(cli,'PROJECT_ROOT',tmp_path)
    def qualify(source):
        if source.name=='2':raise CommandRejected('Source is not a completed hands-off deflection calibration run')
        return 'runs/rebot_gravity_manual/1'
    monkeypatch.setattr(cli,'qualify_source',qualify)
    assert cli.recent_calibration()=='runs/rebot_gravity_manual/1'
    assert '复用' in capsys.readouterr().out


def test_no_valid_calibration_reports_rejection_reason(tmp_path,monkeypatch,capsys):
    from evo_rlt.cli import rebot_record_trial as cli
    parent=tmp_path/'runs/rebot_gravity_manual';(parent/'1').mkdir(parents=True)
    monkeypatch.setattr(cli,'PROJECT_ROOT',tmp_path)
    def expired(source):raise CommandRejected('Deflection calibration hardware/model binding changed')
    monkeypatch.setattr(cli,'qualify_source',expired)
    assert cli.recent_calibration() is None
    assert 'hardware/model binding changed' in capsys.readouterr().out
