"""Native recorder integration, with isolated simulated owners (no real CAN)."""
from contextlib import nullcontext
from functools import partial
import inspect
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.record import backend as backend
from evo_rlt.adapters.lerobot.rebot.controller import PairController
from evo_rlt.adapters.lerobot.rebot import RebotFollower, RebotLeader, RebotFollowerConfig, RebotLeaderConfig
from evo_rlt.adapters.lerobot.embodiment import RecordingSession
from evo_rlt.adapters.lerobot.rebot.session import _PolicyDispatcher
from evo_rlt.adapters.lerobot.record.hil import PolicySyncDualArmExecutor
from evo_rlt.adapters.lerobot.rebot.dual_control import KEYS, physical_to_action
from evo_rlt.adapters.lerobot.rebot.dual_session import ArmOwner, DualArmSession, PairStopped
from tests.rebot.test_control import control_plant, runtime_factory
from tests.rebot.test_owner_session import rows, assert_parked


def record_plant(spec, emit):
    robot = control_plant(spec, emit)
    # Match the registered physical ranges while keeping all motors simulated.
    limits = [(-145., 145.), (0., 170.), (0., 200.), (-80., 90.),
              (-90., 90.), (-130., 130.), (0., 270.)]
    if spec.role == 'leader':
        limits[1], limits[2], limits[6] = (-3., 170.), (-1., 200.), (-2., 270.)
    robot.config.joint_limits = dict(zip(robot.config.joint_limits, limits))
    return robot


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path/'home'))
    owners = [ArmOwner(r, p, record_plant, runtime_factory=runtime_factory)
              for r,p in [('follower','can0'),('leader','can1')]]
    obj = PairController(owners, {}, tmp_path/'trace', manual_enabled=True,
                    session_factory=partial(DualArmSession, project=tmp_path/'project'))
    yield obj
    try: obj.close()
    except PairStopped: pass


class SimulatedSession(RecordingSession):
    warmup_while_parked = parked_between_episodes = True
    def __init__(self, pair):
        robot, teleop = RebotFollower(RebotFollowerConfig()), RebotLeader(RebotLeaderConfig())
        super().__init__(robot, teleop)
        robot._session = teleop._session = self
        robot.config.cameras = pair.cameras
        self.controller = pair
        self.policy_dispatcher = _PolicyDispatcher(pair)
        self.diagnostics_dir = pair.output_dir
    def prepare(self): self.controller.prepare()
    def enter_episode(self): self.controller.connect()
    def exit_episode(self): self.controller.park()
    def warmup_observation(self): return self.controller.warmup_observation()
    def emit(self, kind, **fields): self.controller._command_event(kind, **fields)
    def close(self): self.controller.close()
    def quiesce(self): self.close()


def proxies(pair):
    session = SimulatedSession(pair)
    return session.robot, session.teleop


def check_traces(pair, generations):
    dirs = sorted(pair.output_dir.iterdir())
    dirs = [d for d in dirs if d.is_dir()]
    assert len(dirs) == generations
    for directory in dirs:
        for role in ('leader','follower'):
            trace = rows(directory, role)
            assert_parked(trace)
            assert next(r for r in trace if r['event']=='isolation')['CAN_socket_probe']=='EPERM'


def test_camera_failure_occurs_only_after_both_prehome_park(pair):
    class Camera:
        is_connected = False
        def connect(self):
            check_traces(pair, 1)
            raise RuntimeError('camera failed')
    pair.cameras['front'] = Camera()
    with pytest.raises(RuntimeError, match='camera failed'): pair.prepare()
    assert not pair.connected


def test_native_executor_never_uses_worker_threads_or_duplicates_dispatch(pair):
    pair.prepare(); pair.connect()
    robot, teleop = proxies(pair)
    executor = PolicySyncDualArmExecutor(robot, teleop, parallel_dispatch=True, dispatcher=robot.session.policy_dispatcher)
    assert executor._pool is None
    # Native loop reads the leader while in policy mode; this must stay read-only.
    assert teleop.get_action() == dict.fromkeys(KEYS, 0.)
    sent = executor.send_action(physical_to_action([0.]*7))
    assert sent == dict.fromkeys(KEYS, 0.)
    assert pair.control.epoch == 1
    pair.park()
    check_traces(pair, 2)


def test_reset_parks_then_reconnects_both_with_fresh_policy_mode(pair):
    pair.prepare(); pair.connect()
    robot, teleop = proxies(pair)
    teleop.set_manual_control(True)
    robot.send_action(teleop.get_action())
    robot.reset()
    assert not robot.is_connected
    check_traces(pair, 2)
    robot.connect()
    assert pair.control.mode == 'position' and pair.control.last_target is None
    pair.park()
    check_traces(pair, 3)


def test_cancel_cannot_reopen_pair(pair):
    pair.prepare(); pair.connect(); pair.session.request_stop()
    with pytest.raises(PairStopped): pair.park()
    with pytest.raises(PairStopped): pair.connect()
    check_traces(pair, 2)


def test_sync_only_rejects_manual_without_torque_change(pair):
    pair.manual_enabled = False
    pair.prepare(); pair.connect()
    with pytest.raises(RuntimeError, match='commissioned'): pair.set_manual(True)
    assert pair.control.mode == 'position'
    pair.park(); check_traces(pair, 2)


@pytest.mark.parametrize('failure', [None, 'load', 'warmup', 'record', 'save', 'rerecord'])
def test_native_backend_orders_prehome_warmup_runtime_and_park(pair, monkeypatch, tmp_path, failure):
    robot, teleop = proxies(pair)
    monkeypatch.setattr(backend, 'make_recording_session', lambda *args: robot.session)
    events = dict(stop_recording=False, exit_early=False, rerecord_episode=False, episode_outcome=None)
    calls = []
    monkeypatch.setattr(backend, 'init_keyboard_listener', lambda **kw:(None,events))
    monkeypatch.setattr(backend, 'log_say', lambda *a,**kw:None)
    monkeypatch.setattr(backend, '_write_schema_metadata', lambda *a,**kw:None)
    monkeypatch.setattr(backend, 'sanity_check_dataset_name', lambda *a:None)
    monkeypatch.setattr(backend, '_configure_rlt_record_policy', lambda *a:None)
    monkeypatch.setattr(backend, 'VideoEncodingManager', lambda *a:nullcontext())
    cfg_policy = NS(type='pi05', pretrained_path=tmp_path, device='cpu', use_amp=False)
    policy = NS(config=cfg_policy, reset=lambda: calls.append('policy_reset'))
    def make_policy(*a,**kw):
        assert not pair.connected
        check_traces(pair,1)
        calls.append('load')
        if failure=='load': raise RuntimeError('load')
        return policy
    monkeypatch.setattr(backend, 'make_policy', make_policy)
    monkeypatch.setattr(backend, 'make_pre_post_processors', lambda **kw:(lambda x:x,lambda x:x))
    def warmup(**kw):
        assert not pair.connected
        calls.append('warmup')
        if failure=='warmup': raise RuntimeError('warmup')
        return np.zeros(7)
    monkeypatch.setattr(backend, '_predict_policy_action_with_acp_inference', warmup)
    class Dataset:
        num_episodes = 0
        root = tmp_path/'dataset'
        repo_id = 'local/test'
        writer = NS(episode_buffer={'size':1})
        def save_episode(self, **kw):
            assert not pair.connected
            calls.append('save')
            if failure=='save': raise RuntimeError('save')
            self.num_episodes += 1
        def finalize(self):
            assert not pair.connected
            calls.append('finalize')
        def clear_episode_buffer(self): calls.append('discard')
    dataset = Dataset()
    def create(*a,**kw):
        dataset.features = kw['features']; dataset.meta = NS(stats={})
        # Real LeRobot.create provides this directory before backend metadata.
        (dataset.root/'meta').mkdir(parents=True,exist_ok=True)
        return dataset
    monkeypatch.setattr(backend, 'LeRobotDataset', NS(create=create))
    def loop(**kw):
        assert pair.connected
        assert calls.index('load') < calls.index('warmup')
        calls.append('record')
        if failure=='rerecord' and calls.count('record')==1:
            events.update(rerecord_episode=True,exit_early=True)
        kw['policy_sync_executor'].send_action(physical_to_action([0.]*7))
        if failure=='record': raise RuntimeError('record')
    monkeypatch.setattr(backend, 'record_loop', loop)
    cfg = backend.RecordConfig(robot=NS(type='seeed_b601_rs_follower'), policy=cfg_policy,
        dataset=backend.DatasetRecordConfig(repo_id='local/test', single_task='task',root=tmp_path/'dataset',
            num_episodes=2,reset_time_s=0,push_to_hub=False),
        policy_sync_to_teleop=True,intervention_state_machine_enabled=False,play_sounds=False)
    expected = pytest.raises(RuntimeError,match=failure) if failure not in (None,'rerecord') else nullcontext()
    with expected: inspect.unwrap(backend.record)(cfg)
    assert pair.closed and not pair.connected
    check_traces(pair, 1 if failure in ('load','warmup') else 4 if failure=='rerecord' else 3 if failure is None else 2)
    if failure is None: assert calls.count('record') == calls.count('save') == 2
    if failure=='rerecord': assert calls.count('record')==3 and calls.count('save')==2 and 'discard' in calls


def test_parked_warmup_resets_vla_and_rl_queues_even_on_error(pair, monkeypatch):
    pair.prepare()
    calls=[]
    policy=NS(config=NS(device='cpu',use_amp=False), reset=lambda:calls.append('reset'),
              set_vla_mode=lambda:calls.append('vla'),set_rl_mode=lambda:calls.append('rl'))
    def predict(**kw):
        calls.append('predict')
        if 'rl' in calls:raise RuntimeError('RL warmup')
    monkeypatch.setattr(backend,'_predict_policy_action_with_acp_inference',predict)
    monkeypatch.setattr(backend,'build_dataset_frame',lambda *a,**kw:{})
    cfg=NS(dataset=NS(single_task='task'),acp_inference=None)
    with pytest.raises(RuntimeError,match='RL warmup'):
        backend._warmup_parked_session(pair,NS(robot_type='b601'),policy,None,None,lambda x:x,NS(features={}),cfg)
    assert calls==['reset','vla','predict','reset','rl','predict','reset','vla']
    assert not pair.connected
@pytest.mark.parametrize('overshoot', [False, True])
@pytest.mark.parametrize('stop_event', ['exit_early', 'stop_recording'])
def test_real_native_loop_space_handoff_and_applied_action_storage(pair, monkeypatch, tmp_path, stop_event, overshoot):
    import torch
    from evo_rlt.adapters.lerobot.record import loop
    from evo_rlt.adapters.lerobot.record.hil import (
        INTERVENTION_STATE_POLICY, INTERVENTION_STATE_ACTIVE, INTERVENTION_STATE_RELEASE)
    pair.prepare(); pair.connect()
    robot, teleop = proxies(pair)
    events = dict(exit_early=False, stop_recording=False, rerecord_episode=False)
    calls=[]; frames=[]
    class Policy:
        config=NS(device='cpu',use_amp=False,input_features={})
        def reset(self): calls.append('policy_reset')
        def set_rl_mode(self): calls.append('rl_mode')
        def set_vla_mode(self): calls.append('vla_mode')
        def interrupt_chunk(self): calls.append('interrupt')
        def pop_step_metadata(self): return NS(phase=0.,source_type=0.)
    class Processor:
        def reset(self): calls.append('processor_reset')
    class Dataset:
        fps=10
        root=tmp_path
        features={k:dict(dtype='float32',shape=(7,),names=list(KEYS)) for k in
                  ['action','observation.state','complementary_info.policy_action']}
        features.update({'complementary_info.state':dict(dtype='float32',shape=(1,),names=None),
                         'complementary_info.is_intervention':dict(dtype='float32',shape=(1,),names=None)})
        episode_buffer={'size':0}
        def add_frame(self, frame):
            frames.append(frame)
            self.episode_buffer['size']+=1
            if len(frames)<3: events['toggle_intervention']=True
            else: events[stop_event]=True
    def predict(**kw):
        calls.append('predict')
        return torch.tensor(list(physical_to_action([5.,-2.,-1.,95.,-100.,140.,300.] if overshoot else [5.]*7).values()))
    monkeypatch.setattr(loop,'_predict_policy_action_with_acp_inference',predict)
    monkeypatch.setattr(loop,'log_say',lambda *a,**kw:None)
    loop.record_loop(robot=robot,teleop=teleop,events=events,fps=10,
        teleop_action_processor=lambda x:x[0],robot_action_processor=lambda x:x[0],
        robot_observation_processor=lambda x:x,policy=Policy(),preprocessor=Processor(),postprocessor=Processor(),
        dataset=Dataset(),control_time_s=2,single_task='test',display_data=False,
        policy_sync_executor=PolicySyncDualArmExecutor(robot,teleop,dispatcher=robot.session.policy_dispatcher), diagnostic_event=robot.session.emit, diagnostics_dir=pair.output_dir,communication_retry_timeout_s=0)
    assert len(frames)==3 and calls.count('predict')==2
    assert [f['complementary_info.state'].item() for f in frames] == [
        INTERVENTION_STATE_POLICY,INTERVENTION_STATE_ACTIVE,INTERVENTION_STATE_RELEASE]
    assert calls.count('policy_reset')==2 and calls.count('processor_reset')==4
    assert calls.count('interrupt')==2
    assert np.max(abs(frames[0]['action'])) < 1.1
    assert frames[0]['complementary_info.policy_action'][0]==5.
    assert all(f['observation.state'].shape==(7,) and f['action'].shape==(7,) for f in frames)
    assert pair.control.mode=='position'
    if overshoot:
        import json
        journal=[json.loads(line) for line in (pair.output_dir/'commands.jsonl').read_text().splitlines()]
        clips=[e for e in journal if e['event']=='policy_target_clipped']
        assert len(clips)==2 and len(clips[0]['clipped_joints'])==6
        assert frames[0]['action'][1]==frames[0]['action'][2]==0.
        assert frames[0]['complementary_info.policy_action'][-1]==50.
        assert clips[0]['bounded_physical_deg'][-1]==270.
        np.testing.assert_allclose(frames[0]['action'],list(next(e for e in journal if e['event']=='policy_applied')['action'].values()))
    pair.park(); check_traces(pair,2)
def stop_aware_plant(spec, emit, stop):
    assert stop is not None and not stop.is_set()
    robot = control_plant(spec, emit)
    emit('stop_event_received')
    return robot


def test_stop_event_is_forwarded_to_each_live_style_factory(pair):
    from dataclasses import replace
    pair.owners = tuple(replace(s,factory=stop_aware_plant,factory_receives_stop=True) for s in pair.owners)
    pair.prepare(); pair.connect(); pair.park()
    directories=[d for d in pair.output_dir.iterdir() if d.is_dir()]
    assert len(directories)==2
    for directory in directories:
        for role in ('leader','follower'):
            assert any(r['event']=='stop_event_received' for r in rows(directory,role))



def test_original_command_error_is_persisted_before_cleanup(pair):
    import json
    pair.prepare();pair.connect()
    action=dict.fromkeys(KEYS,0.);action[KEYS[2]]=float('nan')
    with pytest.raises(ValueError,match='finite'):pair.send(action)
    events=[json.loads(line) for line in (pair.output_dir/'commands.jsonl').read_text().splitlines()]
    assert events[-1]['event']=='command_failed' and 'finite' in events[-1]['error']
    assert 'nan' in events[-1]['requested_action_repr']
    with pytest.raises(PairStopped):pair.park()
    check_traces(pair,2)
