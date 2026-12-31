"""Run the dual CLI with isolated fake motors but REAL dataset/video writers."""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("lerobot.cameras")
import torch

from tests.rebot.test_session import pair, proxies, check_traces  # noqa: F401


@pytest.mark.parametrize("mode", ['sync', 'manual', 'manual_terminal'])
def test_dual_cli_saves_and_reopens_real_videos_actions_and_episode_labels(pair, monkeypatch, tmp_path, mode, request):
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from evo_rlt.adapters.lerobot.record import backend, loop, runner
    terminal = mode == 'manual_terminal'
    fps = 1 if terminal else 10
    hil = mode != 'sync'
    if terminal:
        import os, pty, termios
        master, slave = pty.openpty()
        stream = os.fdopen(slave, 'r')
        saved_tty = termios.tcgetattr(slave)
        monkeypatch.setattr(sys, 'stdin', stream)
        # Explicitly restore/close even when an assertion fails.
        request.addfinalizer(lambda: os.close(master))
        request.addfinalizer(stream.close)
    # These are the only motors used: the pair fixture's owners deny real CAN.
    class Camera:
        height = width = 32
        is_connected = False
        def __init__(self, shade): self.shade = shade
        def connect(self): self.is_connected = True
        def disconnect(self): self.is_connected = False
        def async_read(self):
            assert self.is_connected
            return np.full((32, 32, 3), self.shade, dtype=np.uint8)

    pair.cameras.update(front=Camera(48), side=Camera(176))
    robot, teleop = proxies(pair)
    monkeypatch.setattr(backend, 'make_recording_session', lambda *args: robot.session)

    cfg_policy = NS(type='pi05', device='cpu', use_amp=False, input_features={})
    monkeypatch.setattr(PreTrainedConfig, 'from_pretrained', classmethod(lambda cls, path: cfg_policy))
    old_chunk = []
    policy = NS(config=cfg_policy, reset=old_chunk.clear)
    monkeypatch.setattr(backend, 'make_policy', lambda *a, **kw: policy)
    class Processor:
        def __call__(self, value): return value
        def reset(self): pass
    monkeypatch.setattr(backend, 'make_pre_post_processors', lambda **kw: (Processor(), Processor()))
    monkeypatch.setattr(backend, '_predict_policy_action_with_acp_inference', lambda **kw: torch.zeros(7))
    events = dict(stop_recording=False, exit_early=False, rerecord_episode=False, episode_outcome=None)
    # Avoid opening keyboard/pedal devices; leave runtime/storage preparation real.
    monkeypatch.setattr(runner, '_patch_double_tap_episode_outcome_listener', lambda *a: None)
    monkeypatch.setattr(runner, '_patch_record_intervention_toggle_key', lambda *a: None)
    monkeypatch.setattr(backend, 'init_keyboard_listener', lambda **kw: (None, events))
    monkeypatch.setattr(backend, 'log_say', lambda *a, **kw: None)
    monkeypatch.setattr(loop, 'log_say', lambda *a, **kw: None)
    calls = 0
    frames_per_episode = 6 if hil else 3
    total_frames = frames_per_episode * 3
    labels = [None, 'success', 'failure']
    def predict(**kw):
        nonlocal calls
        calls += 1
        if old_chunk:
            return old_chunk.pop(0)
        return torch.zeros(7)
    monkeypatch.setattr(loop, '_predict_policy_action_with_acp_inference', predict)
    original_add_frame = LeRobotDataset.add_frame
    added = []
    def observe_frame(self, frame, *args, **kwargs):
        result = original_add_frame(self, frame, *args, **kwargs)
        added.append(frame)
        step = len(added) % frames_per_episode
        if hil and step in (1, 3):
            if terminal:
                os.write(master, b' ')  # Actual terminal input, not injected event flags.
            else:
                events['toggle_intervention'] = True  # S0, S1, S1, S2, S0, S0.
        if step == 0:
            if terminal:
                key = [b'\x1b[C', b's', b'f'][len(added)//frames_per_episode-1]
                os.write(master, key)
            else:
                events.update(exit_early=True, episode_outcome=labels[len(added)//frames_per_episode-1])
        return result
    monkeypatch.setattr(LeRobotDataset, 'add_frame', observe_frame)

    # Verify park BEFORE real save and preserve the genuine writer implementation.
    original_save = LeRobotDataset.save_episode
    saves = []
    def observe_save(self, *args, **kwargs):
        assert not pair.connected
        check_traces(pair, self.num_episodes + 2)
        saves.append(self.num_episodes)
        return original_save(self, *args, **kwargs)
    monkeypatch.setattr(LeRobotDataset, 'save_episode', observe_save)
    # Runtime patches are class-wide; restore them after this test.
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    monkeypatch.setattr(LeRobotDatasetMetadata, '_flush_metadata_buffer', LeRobotDatasetMetadata._flush_metadata_buffer)

    root = Path(__file__).resolve().parents[2]
    record_cfg = root/'configs/hardware/dual_rebot_record.json'
    if not record_cfg.is_file():
        pytest.skip('Lab-local dual_rebot_record.json not present in public overlay checkout')
    from evo_rlt.cli import rebot_record as cli
    project = tmp_path/'cli_project'
    (project/'configs/hardware').mkdir(parents=True)
    (project/'configs/hardware/dual_rebot_record.json').write_bytes(record_cfg.read_bytes())
    from evo_rlt.cli import rebot_plan
    monkeypatch.setattr(rebot_plan,'recording_plan',lambda args,project:dict(
        policy_type='pi05',execution_blockers=[],
        setup_json=str(project/'configs/hardware/dual_rebot_record.json')))
    model = tmp_path/'policy'; model.mkdir(); (model/'config.json').write_text('{}')
    monkeypatch.setattr(cli, 'ROOT', project)
    monkeypatch.chdir(tmp_path)
    args = ['--execute', '--policy-path', str(model), '--episodes', '3',
            '--episode-seconds', '10' if terminal else '5', '--reset-seconds', '0', '--device', 'cpu',
            '--fps', str(fps), '--keyboard-source', 'terminal' if terminal else 'desktop']
    if hil:
        # Only the fake session factory consumes this configuration; it cannot
        # create a live driver or load a production commissioning profile.
        args += ['--manual-profile', str(project/'simulated-only.json')]
    assert cli.record_main(args) == 0
    if terminal:
        assert termios.tcgetattr(slave) == saved_tty
    assert saves == [0, 1, 2] and calls == (12 if hil else 9) and pair.closed
    check_traces(pair, 4)

    datasets = [d for d in (project/'runs/datasets').iterdir() if d.is_dir()]; assert len(datasets) == 1
    data_root = datasets[0]
    info = json.loads((data_root/'meta/info.json').read_text())
    assert (info['total_episodes'], info['total_frames']) == (3, total_frames)
    table = pq.read_table(list((data_root/'data').rglob('*.parquet'))).to_pydict()
    assert table['episode_index'] == sum(([i]*frames_per_episode for i in range(3)), [])
    assert table['frame_index'] == list(range(frames_per_episode))*3
    np.testing.assert_allclose(table['timestamp'], [i/fps for i in range(frames_per_episode)]*3)
    np.testing.assert_allclose(table['action'], np.zeros((total_frames, 7)))
    expected_policy = np.zeros((total_frames, 7))
    np.testing.assert_allclose(table['complementary_info.policy_action'], expected_policy)
    states = np.asarray(table['complementary_info.state']).reshape(-1).tolist()
    flags = np.asarray(table['complementary_info.is_intervention']).reshape(-1).tolist()
    assert states == ([0, 1, 1, 2, 0, 0]*3 if hil else [0]*total_frames)
    assert flags == ([0, 1, 1, 0, 0, 0]*3 if hil else [0]*total_frames)
    journal = [json.loads(line) for line in (pair.output_dir/'commands.jsonl').read_text().splitlines()]
    if terminal:
        assert len([e for e in journal if e['event']=='keyboard_ready']) == 3
        assert len([e for e in journal if e['event']=='keyboard_event' and e['key']=='space']) == 6
    applied = [e for e in journal if e['event'] in ('policy_applied', 'manual_applied')]
    assert len(applied) == total_frames
    np.testing.assert_allclose(table['action'], [list(e['action'].values()) for e in applied])
    if hil:
        assert len([e for e in journal if e['event']=='manual_entered']) == 3
        assert len([e for e in journal if e['event']=='manual_released']) == 3
        assert len([e for e in journal if e['event']=='manual_applied']) == 6
        releases = [e['event'] for e in journal if e['event'].startswith('release_')]
        assert releases == ['release_policy_cache_reset', 'release_fresh_observation', 'release_policy_inferred'] * 3
    episodes = pq.read_table(list((data_root/'meta/episodes').rglob('*.parquet'))).to_pydict()
    assert episodes['episode_success'] == labels
    assert episodes['length'] == [frames_per_episode]*3
    assert (data_root/'meta/stats.json').is_file() and (data_root/'meta/tasks.parquet').is_file()

    # A new reader must decode both views for EVERY saved frame, including final frames.
    reader = LeRobotDataset('local/eval_rebot',
                           root=data_root, video_backend='pyav')
    assert len(reader) == total_frames
    for i in range(total_frames):
        sample = reader[i]
        assert sample['action'].shape == sample['observation.state'].shape == (7,)
        for view, shade in [('front', 48), ('side', 176)]:
            pixels = sample[f'observation.images.{view}']
            assert tuple(pixels.shape) == (3, 32, 32)
            assert abs(float(pixels.mean())*255 - shade) < 8
