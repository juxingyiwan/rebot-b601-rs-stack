"""Real POSIX pseudo-terminal bytes; no desktop or motor access."""
import io
import os
import pty
import termios
import time

import pytest

from evo_rlt.adapters.lerobot.record.terminal_keyboard import TerminalKeyboard, require_terminal


@pytest.fixture
def terminal():
    master, slave = pty.openpty()
    stream = os.fdopen(slave, 'r')
    trace = []
    listener = TerminalKeyboard(stream=stream, emit=lambda kind, **kw: trace.append((kind, kw)),
                                episode_success_key='s', episode_failure_key='f')
    original = termios.tcgetattr(slave)
    try:
        yield master, slave, listener, trace
    finally:
        listener.stop()
        assert termios.tcgetattr(slave) == original
        stream.close(); os.close(master)


def test_non_terminal_rejected_before_use():
    with pytest.raises(RuntimeError, match='interactive terminal'):
        require_terminal(io.StringIO(' '))


@pytest.mark.parametrize('keys,outcome',[(b'r','success'),(b'rr','failure')])
def test_native_full_episode_r_single_double_tap(terminal,keys,outcome):
    master,slave,_,_=terminal
    with os.fdopen(os.dup(slave),'r') as stream:
        listener=TerminalKeyboard(stream=stream,emit=lambda *a,**k:None,
            double_tap_episode_outcome_key='r',double_tap_episode_outcome_window_s=.04)
        with listener.active():
            os.write(master,keys);listener.poll();time.sleep(.08)
            assert listener.events['episode_outcome']==outcome and listener.events['exit_early']


def test_r_outcome_timer_is_discarded_before_reset(terminal):
    master,slave,_,_=terminal
    with os.fdopen(os.dup(slave),'r') as stream:
        listener=TerminalKeyboard(stream=stream,emit=lambda *a,**k:None,
            double_tap_episode_outcome_key='r',double_tap_episode_outcome_window_s=.04)
        with listener.active():
            os.write(master,b'r');listener.poll();listener.discard_pending();time.sleep(.08)
            assert listener.events['episode_outcome'] is None and not listener.events['exit_early']


def test_native_critical_r_key_keeps_phase_event_without_outcome_timer(terminal):
    master,slave,_,_=terminal
    with os.fdopen(os.dup(slave),'r') as stream:
        listener=TerminalKeyboard(stream=stream,emit=lambda *a,**k:None,rl_phase_key='r')
        with listener.active():
            os.write(master,b'r');listener.poll()
            assert listener.events['start_rl_phase'] and listener.events['episode_outcome'] is None


def test_space_is_immediate_without_enter_and_not_repeated(terminal):
    master, slave, listener, trace = terminal
    with listener.active():
        attrs = termios.tcgetattr(slave)
        assert not attrs[3] & (termios.ICANON | termios.ECHO)
        assert attrs[3] & termios.ISIG  # Ctrl+C continues to use the homing signal handler.
        os.write(master, b' '); listener.poll()
        assert listener.events['toggle_intervention']
        listener.events['toggle_intervention'] = False
        os.write(master, b'    '); listener.poll()
        assert not listener.events['toggle_intervention']
        time.sleep(1.01)
        os.write(master, b' '); listener.poll()
        assert listener.events['toggle_intervention']
    assert len([e for e in trace if e[0]=='keyboard_event']) == 2
    assert '_poll_input' not in listener.events


@pytest.mark.parametrize('key,event', [(b'\x1b', 'stop_recording'),
    (b'\x1b[D', 'rerecord_episode'), (b'\x1b[C', 'exit_early'), (b's', 'success'), (b'f', 'failure')])
def test_cancel_reset_and_outcomes_use_native_events(terminal, key, event):
    master, _, listener, _ = terminal
    with listener.active():
        os.write(master, key); listener.poll()
        if key == b'\x1b':
            time.sleep(.06); listener.poll()
        if event in ('success', 'failure'):
            assert listener.events['episode_outcome'] == event
        else:
            assert listener.events[event]
        assert listener.events['exit_early']


def test_fragmented_arrow_and_paste_cannot_toggle_manual(terminal):
    master, _, listener, trace = terminal
    with listener.active():
        os.write(master, b'\x1b'); listener.poll()
        os.write(master, b'[D'); listener.poll()
        assert listener.events['rerecord_episode'] and not listener.events['stop_recording']
        os.write(master, b'\x1b[200~ a pasted space s f \x1b[201~'); listener.poll()
        assert not listener.events['toggle_intervention']
        assert listener.events['episode_outcome'] is None
    assert not any(e[0]=='keyboard_event' and e[1]['key']=='space' for e in trace)


def test_old_warmup_keys_flushed_and_tty_restored_on_error(terminal):
    master, slave, listener, _ = terminal
    original = termios.tcgetattr(slave)
    os.write(master, b' ')
    with pytest.raises(RuntimeError, match='simulated'):
        with listener.active():
            listener.poll()
            assert not listener.events['toggle_intervention']
            raise RuntimeError('simulated recording error')
    assert termios.tcgetattr(slave) == original
def test_startup_banner_and_key_feedback_prompts(terminal, capsys):
    master, slave, _, _ = terminal
    with os.fdopen(os.dup(slave), 'r') as stream:
        listener = TerminalKeyboard(
            stream=stream,
            emit=lambda *a, **k: None,
            episode_success_key='s',
            episode_failure_key='f',
            startup_banner_fn=lambda: "[双臂已使能 · 键盘就绪] 测试面板",
        )
        with listener.active():
            os.write(master, b'\x1b[D')
            listener.poll()
            os.write(master, b's')
            listener.poll()
        out = capsys.readouterr().out
        assert "[双臂已使能 · 键盘就绪] 测试面板" in out
        assert "[收到 ←]" in out
        assert "[收到 s]" in out

    with os.fdopen(os.dup(slave), 'r') as stream:
        r_listener = TerminalKeyboard(
            stream=stream,
            emit=lambda *a, **k: None,
            double_tap_episode_outcome_key='r',
            double_tap_episode_outcome_window_s=0.04,
        )
        with r_listener.active():
            os.write(master, b'r')
            r_listener.poll()
            time.sleep(0.08)
        out_single = capsys.readouterr().out
        assert "[收到 r]" in out_single
        assert "[本集结算: 成功 (+1)]" in out_single

        with r_listener.active():
            os.write(master, b'rr')
            r_listener.poll()
        out_double = capsys.readouterr().out
        assert "[本集结算: 失败 (0)]" in out_double


def test_cube2box_recording_plans_default_to_teleop_standby_onekey_r():
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "configs/recording/cube2box_dual_can.json",
        "configs/recording/cube2box_dual_can.cluster.json",
    ):
        plan = json.loads((repo_root / rel).read_text(encoding="utf-8"))
        assert plan["start_with_teleop"] is True, rel
        assert plan["only_critical"] is True, rel
        assert plan["phase_mode"] == "manual", rel
        assert plan["online_replay"] is True, rel
        assert plan["policy_sync_leader"] is False, rel
        assert plan["episode_seconds"] == 120, rel
        assert plan["rtc"] is True, rel
        assert plan["data_root"] == "runs/cube2box/active", rel
        assert plan["data_root"] == "runs/cube2box/active", rel
        assert plan["fixed_dataset_dir"] is True, rel
        assert plan["dataset_tag"] == "dataset_current", rel

def test_terminal_keyboard_homing_only_filters_to_left_and_escape(terminal):
    master, _, listener, _ = terminal
    with listener.active():
        listener.set_homing_only(True)
        os.write(master, b' r')
        listener.poll()
        assert not listener.events['toggle_intervention']
        assert listener.events['episode_outcome'] is None

        os.write(master, b'\x1b[D')
        listener.poll()
        assert listener.events['rerecord_episode'] and listener.events['exit_early']
        listener.events['rerecord_episode'] = False
        listener.events['exit_early'] = False

        os.write(master, b'\x1b')
        listener.poll()
        time.sleep(.06)
        listener.poll()
        assert listener.events['stop_recording'] and listener.events['exit_early']
        listener.events['stop_recording'] = False
        listener.events['exit_early'] = False

        listener.set_homing_only(False)
        os.write(master, b' ')
        listener.poll()
        assert listener.events['toggle_intervention']
    assert not listener.homing_only


def _run_deferred_terminal_record_scenario(monkeypatch, tmp_path, *, num_episodes, step_script, homing_script=None):
    import contextlib
    import sys
    from types import SimpleNamespace as NS

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from evo_rlt.adapters.lerobot.record import backend, loop

    master, slave = pty.openpty()
    stream = os.fdopen(slave, 'r')
    saved_tty = termios.tcgetattr(slave)
    monkeypatch.setattr(sys, 'stdin', stream)

    try:
        saves = []
        discards = []
        counters = {'enter': 0, 'tick': 0}

        class FakeRobot:
            name = 'fake_b601'
            robot_type = 'fake_b601'
            cameras = {}
            action_features = {'shoulder_pan.pos': float, 'shoulder_lift.pos': float}
            observation_features = {'shoulder_pan.pos': float, 'shoulder_lift.pos': float}

            def connect(self):
                pass

            def get_observation(self):
                return {'shoulder_pan.pos': 0.0, 'shoulder_lift.pos': 0.0}

            def send_action(self, action):
                counters['tick'] += 1
                step_script(master, counters['enter'], counters['tick'], saves, discards)
                return dict(action)

        class FakeTeleop:
            name = 'fake_leader'

            def connect(self):
                pass

            def get_action(self):
                return {'shoulder_pan.pos': 0.0, 'shoulder_lift.pos': 0.0}

            def set_manual_control(self, enabled):
                pass

        class FakeSession:
            warmup_while_parked = True
            parked_between_episodes = True
            diagnostics_dir = tmp_path / 'rebot_diag'
            policy_dispatcher = None
            connected = False

            def __init__(self):
                self.robot = FakeRobot()
                self.teleop = FakeTeleop()

            def prepare(self):
                self.diagnostics_dir.mkdir(parents=True, exist_ok=True)

            def enter_episode(self):
                self.connected = True
                counters['enter'] += 1
                counters['tick'] = 0

            def exit_episode(self):
                self.connected = False
                if homing_script is not None:
                    homing_script(master, counters['enter'], saves, discards)

            def warmup_observation(self):
                return self.robot.get_observation()

            def data_context(self):
                return None

            def emit(self, kind, **fields):
                pass

            def quiesce(self):
                self.connected = False

            def close(self):
                self.connected = False

        session = FakeSession()

        features = {
            'observation.state': {'dtype': 'float32', 'shape': (2,), 'names': ['shoulder_pan.pos', 'shoulder_lift.pos']},
            'action': {'dtype': 'float32', 'shape': (2,), 'names': ['shoulder_pan.pos', 'shoulder_lift.pos']},
            'complementary_info.policy_action': {
                'dtype': 'float32',
                'shape': (2,),
                'names': ['shoulder_pan.pos', 'shoulder_lift.pos'],
            },
        }

        class FakeDataset:
            fps = 30
            root = tmp_path / 'dataset'
            repo_id = 'local/test_deferred'

            def __init__(self):
                self.root.mkdir(parents=True, exist_ok=True)
                self.features = features
                self.num_episodes = 0
                self.meta = NS(stats={}, info={'features': features})
                self.writer = NS(episode_buffer={'size': 0, 'frames': []})

            def add_frame(self, frame):
                self.writer.episode_buffer['frames'].append(frame)
                self.writer.episode_buffer['size'] += 1

            def clear_episode_buffer(self, delete_images=True):
                discards.append(len(self.writer.episode_buffer['frames']))
                self.writer.episode_buffer['frames'].clear()
                self.writer.episode_buffer['size'] = 0

            def save_episode(self, extra_episode_metadata=None, **kwargs):
                saves.append((self.num_episodes, extra_episode_metadata, len(self.writer.episode_buffer['frames'])))
                self.num_episodes += 1
                self.writer.episode_buffer['frames'].clear()
                self.writer.episode_buffer['size'] = 0

            def finalize(self):
                pass

        fake_ds = FakeDataset()

        class FakePolicy:
            config = NS(
                type='rlt_ac',
                pretrained_path=None,
                device='cpu',
                use_amp=False,
                chunk_length=2,
                action_dim=2,
                input_features={},
                phase_mode='manual',
            )

            def __init__(self):
                self.phase = 0.0

            def reset(self):
                pass

            def set_rl_mode(self):
                self.phase = 1.0

            def set_vla_mode(self):
                self.phase = 0.0

            def interrupt_chunk(self):
                pass

            def pop_step_metadata(self):
                return NS(phase=self.phase, source_type=1.0)

            def encode_replay_observation(self, batch):
                return torch.ones(1, 4), torch.zeros(1, 2, 2)

        class IdentityProcessor:
            def __call__(self, value):
                return value

            def reset(self):
                pass

        policy = FakePolicy()
        monkeypatch.setattr(loop, 'Teleoperator', FakeTeleop)
        monkeypatch.setattr(backend, 'make_recording_session', lambda *a, **k: session)
        monkeypatch.setattr(backend, 'make_default_processors', lambda: (lambda x: x[0], lambda x: x[0], lambda x: x))
        monkeypatch.setattr(backend, 'aggregate_pipeline_dataset_features', lambda **kw: dict(features))
        monkeypatch.setattr(backend, 'combine_feature_dicts', lambda *a: dict(features))
        monkeypatch.setattr(backend, 'create_initial_features', lambda **kw: dict(features))
        monkeypatch.setattr(backend, '_ensure_human_inloop_compatible_features', lambda *a, **k: None)
        monkeypatch.setattr(backend, '_add_collector_policy_id_feature', lambda *a, **k: None)
        monkeypatch.setattr(backend, '_write_schema_metadata', lambda *a, **k: None)
        monkeypatch.setattr(backend, 'persist_data_context', lambda *a, **k: None)
        monkeypatch.setattr(backend, 'sanity_check_dataset_name', lambda *a, **k: None)
        monkeypatch.setattr(backend.LeRobotDataset, 'create', classmethod(lambda cls, *a, **k: fake_ds))
        monkeypatch.setattr(backend, 'VideoEncodingManager', lambda ds: contextlib.nullcontext())
        monkeypatch.setattr(sys, 'argv', ['pytest'])
        monkeypatch.setattr(PreTrainedConfig, 'from_pretrained', classmethod(lambda cls, p, **kw: policy.config))
        monkeypatch.setattr(backend, 'make_policy', lambda *a, **k: policy)
        monkeypatch.setattr(backend, 'make_pre_post_processors', lambda **kw: (IdentityProcessor(), IdentityProcessor()))
        monkeypatch.setattr(backend, 'rename_stats', lambda s, m: s)
        monkeypatch.setattr(backend, '_predict_policy_action_with_acp_inference', lambda **kw: torch.zeros(2))
        monkeypatch.setattr(backend, 'log_say', lambda *a, **k: None)
        monkeypatch.setattr(loop, 'log_say', lambda *a, **k: None)
        monkeypatch.setattr(loop, '_predict_policy_action_with_acp_inference', lambda **kw: torch.zeros(2))
        monkeypatch.setattr(loop, 'precise_sleep', lambda d: None)

        cfg = backend.RecordConfig(
            robot=NS(),
            teleop=NS(),
            policy=policy.config,
            dataset=backend.DatasetRecordConfig(
                repo_id='local/test_deferred',
                single_task='cube',
                root=fake_ds.root,
                fps=30,
                num_episodes=num_episodes,
                episode_time_s=120,
                reset_time_s=0,
                push_to_hub=False,
            ),
            input_backend='terminal',
            policy_sync_to_teleop=False,
            intervention_state_machine_enabled=True,
            intervention_toggle_key=' ',
            rlt=backend.RLTRecordConfig(
                enable=True,
                online_replay=True,
                phase_mode='manual',
                rl_phase_key='r',
                skip_prefix_recording=True,
                rl_phase_key_toggles_episode=True,
                start_in_teleop=True,
                rl_phase_double_tap_window_s=0.05,
                rtc_enabled=False,
                chunk_length=2,
                chunk_exec_steps=2,
            ),
            enable_episode_outcome_labeling=True,
            require_episode_success_label=True,
            play_sounds=False,
        )
        backend.record(cfg)
        assert termios.tcgetattr(slave) == saved_tty
        return fake_ds, saves, discards
    finally:
        stream.close()
        os.close(master)


def test_deferred_save_undoes_previous_episode_on_left_arrow_before_next_r_and_commits_on_next_r(
    monkeypatch, tmp_path, capsys
):
    import json
    import torch

    def step_script(master, enter, k, saves, discards):
        if enter == 1:
            if k == 1:
                os.write(master, b'r')
            elif k == 3:
                os.write(master, b'r')
            elif k == 4:
                time.sleep(0.08)
        elif enter == 2:
            if k == 2:
                assert len(saves) == 0
                os.write(master, b'\x1b[D')
        elif enter == 3:
            if k == 1:
                assert len(discards) == 1 and len(saves) == 0
                os.write(master, b'r')
            elif k == 3:
                os.write(master, b'r')
            elif k == 4:
                os.write(master, b'r')
        elif enter == 4:
            if k == 1:
                assert len(saves) == 0
                os.write(master, b' ')
            elif k == 3:
                assert len(saves) == 0
                os.write(master, b'r')
            elif k == 5:
                assert len(saves) == 1
                os.write(master, b'r')
            elif k == 6:
                time.sleep(0.08)

    fake_ds, saves, discards = _run_deferred_terminal_record_scenario(
        monkeypatch, tmp_path, num_episodes=2, step_script=step_script
    )
    out = capsys.readouterr().out
    assert '[已撤回上一集]' in out
    assert '[本集待落盘]' in out
    assert len(discards) == 1
    assert [s[1]['episode_success'] for s in saves] == ['failure', 'success']
    assert saves[0][1]['human_intervention_intervals'] == []
    txs = torch.load(fake_ds.root / 'online_replay' / 'chunk_transitions_train.pt', weights_only=False)
    by_ep = {}
    for tx in txs:
        by_ep.setdefault(int(tx['episode_id']), []).append(tx)
    assert sorted(by_ep.keys()) == [0, 1]
    assert float(by_ep[0][-1]['reward_seq'].sum()) == 0.0
    assert float(by_ep[1][-1]['reward_seq'].sum()) == 1.0
    intervals = json.loads((fake_ds.root / 'critical_phase_intervals.json').read_text())
    assert [x['outcome'] for x in intervals] == ['failure', 'success']


def test_deferred_save_regrets_during_homing_and_commits_pending_on_esc(monkeypatch, tmp_path):
    import torch

    def step_script(master, enter, k, saves, discards):
        if enter == 1:
            if k == 1:
                os.write(master, b'r')
            elif k == 3:
                os.write(master, b'r')
            elif k == 4:
                time.sleep(0.08)
        elif enter == 2:
            if k == 1:
                assert len(discards) == 1 and len(saves) == 0
                os.write(master, b'r')
            elif k == 3:
                os.write(master, b'r')
            elif k == 4:
                time.sleep(0.08)
        elif enter == 3:
            if k == 2:
                assert len(saves) == 0
                os.write(master, b'\x1b')
                time.sleep(0.06)

    def homing_script(master, enter, saves, discards):
        if enter == 1:
            os.write(master, b' r\x1b[D')

    fake_ds, saves, discards = _run_deferred_terminal_record_scenario(
        monkeypatch, tmp_path, num_episodes=2, step_script=step_script, homing_script=homing_script
    )
    assert len(discards) == 1
    assert len(saves) == 1
    assert saves[0][1]['episode_success'] == 'success'
    txs = torch.load(fake_ds.root / 'online_replay' / 'chunk_transitions_train.pt', weights_only=False)
    assert len(txs) > 0 and all(int(tx['episode_id']) == 0 for tx in txs)
    assert float(txs[-1]['reward_seq'].sum()) == 1.0
def test_format_recent_episodes_table_keeps_last_five_with_absolute_idx():
    from evo_rlt.adapters.lerobot.record.backend import (
        _terminal_display_width,
        format_recent_episodes_table,
    )

    entries = [
        {"idx": 0, "press": "r", "outcome": "success", "frames": 100, "committed": True},
        {"idx": 1, "press": "double r", "outcome": "failure", "frames": 110, "committed": True},
        {"idx": 2, "press": "r", "outcome": "success", "frames": 120, "committed": True},
        {"idx": 3, "press": "double r", "outcome": "failure", "frames": 130, "committed": True},
        {"idx": 4, "press": "r", "outcome": "success", "frames": 140, "committed": True},
        {"idx": 5, "press": "double r", "outcome": "failure", "frames": 150, "committed": True},
        {"idx": 6, "press": "r", "outcome": "success", "frames": 160, "committed": False},
    ]
    table = format_recent_episodes_table(entries, max_rows=5, indent="  ")
    box_lines = [ln for ln in table.splitlines() if ln.lstrip().startswith(("+", "|"))]
    widths = {_terminal_display_width(ln) for ln in box_lines}
    assert len(widths) == 1
    data_lines = [ln for ln in box_lines if ln.lstrip().startswith("|")][1:]
    assert len(data_lines) == 5
    idxs = [ln.split("|")[1].strip() for ln in data_lines]
    assert idxs == ["2", "3", "4", "5", "6"]
    assert "double r" in data_lines[1]
    assert "失败 (0)" in data_lines[1]
    assert "已落盘" in data_lines[1]
    assert "待落盘(左键可撤)" in data_lines[-1]


def test_terminal_record_prints_recent_five_table_and_updates_on_undo(monkeypatch, tmp_path, capsys):
    def step_script(master, enter, k, saves, discards):
        # enter 1: idx=0 double r (failure), later undone at enter 2
        if enter in (1, 4, 6):
            if k == 1:
                os.write(master, b"r")
            elif k == 3:
                os.write(master, b"r")
            elif k == 4:
                os.write(master, b"r")
        elif enter == 2:
            if k == 2:
                os.write(master, b"\x1b[D")
        elif enter in (3, 5, 7, 8):
            if k == 1:
                os.write(master, b"r")
            elif k == 3:
                os.write(master, b"r")
            elif k == 4:
                time.sleep(0.08)

    fake_ds, saves, discards = _run_deferred_terminal_record_scenario(
        monkeypatch, tmp_path, num_episodes=6, step_script=step_script
    )
    out = capsys.readouterr().out
    assert len(discards) == 1
    assert len(saves) == 6
    assert [s[0] for s in saves] == [0, 1, 2, 3, 4, 5]
    assert [s[1]["episode_success"] for s in saves] == [
        "success",
        "failure",
        "success",
        "failure",
        "success",
        "success",
    ]

    before_undo, after_undo = out.split("[已撤回上一集]", 1)
    assert "double r" in before_undo
    assert "待落盘(左键可撤)" in before_undo

    marker = "最近 5 集按键与成败核对表（最多显示最近 5 集，绝对 idx）："
    assert marker in after_undo
    last_table = marker + after_undo.rsplit(marker, 1)[1]
    data_lines = [ln for ln in last_table.splitlines() if ln.lstrip().startswith("|")][1:]
    parsed = [[cell.strip() for cell in ln.split("|")[1:-1]] for ln in data_lines]
    assert [(row[0], row[1], row[2], row[4]) for row in parsed] == [
        ("1", "double r", "失败 (0)", "已落盘"),
        ("2", "r", "成功 (+1)", "已落盘"),
        ("3", "double r", "失败 (0)", "已落盘"),
        ("4", "r", "成功 (+1)", "已落盘"),
        ("5", "r", "成功 (+1)", "已落盘"),
    ]
    assert fake_ds.num_episodes == 6


def test_terminal_r_key_counts_buffered_double_tap(terminal):
    master, slave, _, _ = terminal
    with os.fdopen(os.dup(slave), "r") as stream:
        listener = TerminalKeyboard(stream=stream, emit=lambda *a, **k: None, rl_phase_key="r")
        with listener.active():
            os.write(master, b"rr")
            listener.poll()
            assert listener.events["start_rl_phase"] == 2
            listener.discard_pending()
            assert listener.events["start_rl_phase"] is False
            os.write(master, b"rr")
            listener.poll()
            assert listener.events["start_rl_phase"] == 2
            listener.set_homing_only(True)
            assert listener.events["start_rl_phase"] is False


def test_deferred_terminal_record_handles_buffered_rr_during_stall_as_failure(monkeypatch, tmp_path, capsys):
    import json
    import torch

    def step_script_failure(master, enter, k, saves, discards):
        if enter == 1:
            if k == 1:
                # Double-tap before episode starts must start cleanly without immediate termination
                os.write(master, b"rr")
            elif k == 3:
                # Double-tap arriving in a single os.read (simulating --no-rtc inference stall)
                os.write(master, b"rr")

    fake_ds, saves, discards = _run_deferred_terminal_record_scenario(
        monkeypatch, tmp_path / "fail_case", num_episodes=1, step_script=step_script_failure
    )
    out = capsys.readouterr().out
    assert len(discards) == 0
    assert len(saves) == 1
    assert saves[0][1]["episode_success"] == "failure"
    assert "[本集结算: 失败 (0)]" in out
    assert "double r" in out
    txs = torch.load(fake_ds.root / "online_replay" / "chunk_transitions_train.pt", weights_only=False)
    assert len(txs) > 0
    assert float(txs[-1]["reward_seq"].sum()) == 0.0
    intervals = json.loads((fake_ds.root / "critical_phase_intervals.json").read_text())
    assert [x["outcome"] for x in intervals] == ["failure"]

    def step_script_start_rr_then_single(master, enter, k, saves, discards):
        if enter == 1:
            if k == 1:
                os.write(master, b"rr")
            elif k == 3:
                os.write(master, b"r")
            elif k == 4:
                time.sleep(0.08)

    fake_ds2, saves2, discards2 = _run_deferred_terminal_record_scenario(
        monkeypatch, tmp_path / "ok_case", num_episodes=1, step_script=step_script_start_rr_then_single
    )
    assert len(discards2) == 0
    assert len(saves2) == 1
    assert saves2[0][1]["episode_success"] == "success"
    txs2 = torch.load(fake_ds2.root / "online_replay" / "chunk_transitions_train.pt", weights_only=False)
    assert len(txs2) > 0
    assert float(txs2[-1]["reward_seq"].sum()) == 1.0
