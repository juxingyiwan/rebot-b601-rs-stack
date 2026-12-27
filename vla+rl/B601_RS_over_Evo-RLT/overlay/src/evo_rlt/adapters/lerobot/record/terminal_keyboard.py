"""Focused terminal input for dual Rebot, using the native recorder events.

No desktop hook, input thread, motor calls, or second keyboard event source.
The main recording loop polls; terminal settings are restored before prompts.
"""
from contextlib import contextmanager
import os
import select
import sys
import termios
import time


def require_terminal(stream=None):
    stream = sys.stdin if stream is None else stream
    try:
        fd = stream.fileno()
        if not os.isatty(fd):
            raise ValueError('stdin is not a terminal')
        termios.tcgetattr(fd)
    except (AttributeError, OSError, ValueError, termios.error) as exc:
        raise RuntimeError('Dual Rebot SPACE control needs an interactive terminal '
                           '(local terminal or ssh -t); stdin cannot be redirected.') from exc
    return fd


class TerminalKeyboard:
    def __init__(self, *, emit, stream=None, intervention_toggle_key=' ',
                 episode_success_key=None, episode_failure_key=None,
                 double_tap_episode_outcome_key=None, double_tap_episode_outcome_window_s=.6,
                 startup_banner_fn=None, **bindings):
        self.fd = require_terminal(stream)
        self.emit = emit
        self.startup_banner_fn = startup_banner_fn
        self.saved = None
        self.events = dict(stop_recording=False, exit_early=False, rerecord_episode=False,
                           episode_outcome=None, episode_outcome_trigger=None, toggle_intervention=False)
        self.bindings = {intervention_toggle_key: 'toggle_intervention'}
        for key, event in [('critical_phase_toggle_key', 'toggle_critical_phase'),
                           ('cp_success_key', 'cp_mark_success'), ('cp_failure_key', 'cp_mark_failure'),
                           ('rl_phase_key', 'start_rl_phase'), ('end_success_key', 'end_phase_success'),
                           ('end_failure_key', 'end_phase_failure')]:
            if bindings.get(key) is not None:
                self.bindings[bindings[key]] = event
        self.outcomes = {k: v for k, v in [(episode_success_key, 'success'),
                                          (episode_failure_key, 'failure')] if k is not None}
        self.pending = b''
        self.escape_at = None
        self.pasting = False
        self.last_space = float('-inf')
        self.homing_only = False
        self.outcome_key=double_tap_episode_outcome_key
        self.outcome_router=None
        if self.outcome_key is not None:
            if self.outcome_key in self.bindings or self.outcome_key in self.outcomes:
                raise ValueError('Outcome key conflicts with another terminal binding')
            from .runner import _DoubleTapEpisodeOutcomeRouter
            self.outcome_router = _DoubleTapEpisodeOutcomeRouter(
                self.events,
                self.outcome_key,
                double_tap_episode_outcome_window_s,
                announce_terminal=True,
            )

    @contextmanager
    def active(self):
        self.saved = termios.tcgetattr(self.fd)
        attrs = termios.tcgetattr(self.fd)
        attrs[3] &= ~(termios.ICANON | termios.ECHO)
        # Keep ISIG: Ctrl+C still reaches the existing paired homing handler.
        attrs[6][termios.VMIN], attrs[6][termios.VTIME] = 1, 0
        try:
            termios.tcflush(self.fd, termios.TCIFLUSH)  # No startup/warmup key can engage manual.
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            self.pending = b''; self.escape_at = None; self.pasting = False
            self.homing_only = False
            self.events['toggle_intervention'] = False
            if 'start_rl_phase' in self.events:
                self.events['start_rl_phase'] = False
            self.events['_poll_input'] = self.poll
            self.emit('keyboard_ready', source='terminal', tty=os.ttyname(self.fd))
            if callable(self.startup_banner_fn):
                print(self.startup_banner_fn(), flush=True)
            else:
                print('[键盘就绪] 在本终端按 SPACE 切换；看到“接管就绪”确认后再拖动。', flush=True)
            yield
        finally:
            self.stop()

    def set_homing_only(self, enabled: bool) -> None:
        self.homing_only = bool(enabled)
        if self.homing_only:
            self.events['toggle_intervention'] = False
            if 'start_rl_phase' in self.events:
                self.events['start_rl_phase'] = False
            if self.outcome_router is not None:
                self.outcome_router.stop()

    def stop(self):
        self.homing_only = False
        if self.outcome_router is not None:self.outcome_router.stop()
        self.events.pop('_poll_input', None)
        if self.saved is not None:
            saved, self.saved = self.saved, None
            termios.tcsetattr(self.fd, termios.TCSANOW, saved)

    def discard_pending(self):
        """Do not let a key typed during a blocking reset engage manual mode."""
        termios.tcflush(self.fd, termios.TCIFLUSH)
        self.pending = b''
        self.escape_at = None
        self.pasting = False
        self.events['toggle_intervention'] = False
        if 'start_rl_phase' in self.events:
            self.events['start_rl_phase'] = False
        if self.outcome_router is not None:self.outcome_router.stop()

    def _key(self, key):
        if self.homing_only and key not in ('left', 'escape'):
            return
        now = time.monotonic()
        if key == 'escape':
            self.events.update(stop_recording=True, exit_early=True)
            print('[收到 Esc] 已请求立即中止采集，正在安全回零并释放双臂...', flush=True)
            action = 'stop_recording'
        elif key == 'left':
            self.events.update(rerecord_episode=True, exit_early=True)
            print('[收到 ←] 已请求作废本集，正在清空当前缓存并准备重录...', flush=True)
            action = 'rerecord_episode'
        elif key == 'right':
            self.events['exit_early'] = True
            print('[收到 →] 已请求提前结束当前阶段...', flush=True)
            action = 'exit_early'
        elif self.outcome_router is not None and key==self.outcome_key:
            self.outcome_router.on_press(key)
            action='episode_outcome_pending'
        elif key in self.bindings:
            action = self.bindings[key]
            if action == 'toggle_intervention':
                # A held key must not toggle repeatedly. Every repeat extends
                # the quiet interval; two deliberate presses need a 1 s gap.
                repeated = now - self.last_space < 1.
                self.last_space = now
                if repeated or self.events.get(action):
                    self.emit('keyboard_repeat_ignored', key='space', source='terminal')
                    return
                print('[收到 SPACE] 正在请求切换；等待两臂确认。', flush=True)
            if action == 'start_rl_phase':
                prev = self.events.get(action, False)
                self.events[action] = (int(prev) if isinstance(prev, (bool, int)) else 0) + 1
            else:
                self.events[action] = True
        elif key in self.outcomes:
            self.events.update(
                episode_outcome=self.outcomes[key],
                episode_outcome_trigger=f"key:{key}",
                exit_early=True,
            )
            label_zh = '成功' if self.outcomes[key] == 'success' else '失败'
            print(f'[收到 {key}] 已标记本集【{label_zh}】，正在结束本集...', flush=True)
            action = 'episode_outcome'
        else:
            return
        self.emit('keyboard_event', key='space' if key == ' ' else key,
                  action=action, source='terminal')

    def poll(self):
        if self.saved is None:
            return
        if select.select([self.fd], [], [], 0)[0]:
            data = os.read(self.fd, 256)
            if not data:
                raise RuntimeError('Terminal input disconnected; stopping through paired homing')
            self.pending += data
        sequences = {b'\x1b[D': 'left', b'\x1b[C': 'right',
                     b'\x1b[A': None, b'\x1b[B': None,
                     b'\x1b[200~': 'paste_start', b'\x1b[201~': 'paste_end'}
        while self.pending:
            matched = next((s for s in sequences if self.pending.startswith(s)), None)
            if matched:
                key = sequences[matched]; self.pending = self.pending[len(matched):]
                self.escape_at = None
                if key in ('paste_start', 'paste_end'):
                    self.pasting = key == 'paste_start'
                elif key and not self.pasting:
                    self._key(key)
                continue
            if self.pending.startswith(b'\x1b'):
                if self.escape_at is None:
                    self.escape_at = time.monotonic()
                if (any(s.startswith(self.pending) for s in sequences)
                        and time.monotonic()-self.escape_at < .05):
                    break
                self.pending = b''; self.escape_at = None
                if not self.pasting:
                    self._key('escape')
                break
            key, self.pending = chr(self.pending[0]).lower(), self.pending[1:]
            if not self.pasting:
                self._key(key)


def init_terminal_keyboard_listener(*, emit, **bindings):
    listener = TerminalKeyboard(emit=emit, **bindings)
    return listener, listener.events
