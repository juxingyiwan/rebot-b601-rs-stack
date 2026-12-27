"""B601 SFT entry: upstream inference with project-owned verified homing."""
from datetime import datetime
from copy import deepcopy
import logging
import math
import os
from pathlib import Path
from unittest.mock import patch

from lerobot.rollout import InteractiveSession, LinkedEvent, RolloutConfig
from lerobot.rollout.controller import RolloutController, RolloutEvent
from lerobot.rollout.strategies.base import BaseStrategy

from .rebot.lifecycle import make_follower
from .rebot.access import control_locks, require_hardware_available, runtime_runs_root
from .rebot.events import Journal
from .rebot.signals import ShutdownSignals
from .rebot.native_policy_robot import make_policy_robot
from .rebot.lifecycle import ThermalReturnRequired


PROJECT_ROOT = Path(__file__).resolve().parents[4]


class SFTStrategy(BaseStrategy):
    def run(self, ctx):
        robot=ctx.hardware.robot_wrapper.inner
        robot.begin_segment(ctx.runtime.cfg.duration)
        try:
            super().run(ctx)
        except ThermalReturnRequired:
            self._engine.pause()
            stop=ctx.runtime.shutdown_event
            (stop.parent if isinstance(stop,LinkedEvent) else stop).set()
            robot.disconnect()  # Shared 65C native home; 70C still disables.
            return
        # Reset/stop have their own cleanup path; natural duration expiry does not.
        if not ctx.runtime.shutdown_event.is_set():
            self._engine.pause()
            life = ctx.hardware.robot_wrapper.inner.sft_home
            life.home('duration')
            robot.reset_command_anchor()
            if getattr(life.monitor, 'shutdown_only', False):
                raise RuntimeError('Feedback recovered for shutdown only; ending policy session after verified home')

    @staticmethod
    def return_to_initial_position(hw, **_):
        life = hw.robot_wrapper.inner.sft_home
        result = life.home('reset')
        hw.robot_wrapper.inner.reset_command_anchor()
        if getattr(life.monitor, 'shutdown_only', False):
            raise RuntimeError('Feedback recovered for shutdown only; ending policy session after verified home')
        return result

    def teardown(self, ctx):
        # Inference cannot own motor commands; do not wait for its stop/join
        # before the motor owner homes and releases the arm (WallX ordering).
        life = ctx.hardware.robot_wrapper.inner.sft_home
        life.block_policy()
        try:
            ctx.hardware.robot_wrapper.inner.disconnect()
        finally:
            if self._engine is not None:
                self._engine.stop()


class SFTController(RolloutController):
    def serve(self):
        # Upstream's idle loop does not poll hardware. Keep the native request
        # ordering, but check feedback/65C on the same motor-owner thread while
        # the operator is deciding when to /start. Never add motor I/O threads.
        if self.stopped:
            raise RuntimeError('SFT controller can serve only once')
        try:
            while not self._global_shutdown.is_set():
                if self._ctx.policy.inference.failed:
                    self._emit(RolloutEvent.ENGINE_FAILED)
                    break
                if self._strategy_failure_traceback is not None:
                    self._emit(RolloutEvent.STRATEGY_FAILED)
                    break
                if self._stop_requested.is_set():
                    break
                robot=self._ctx.hardware.robot_wrapper.inner
                try:
                    robot.check_health()
                except ThermalReturnRequired:
                    self._ctx.policy.inference.pause()
                    self._global_shutdown.set()
                    robot.disconnect()
                    break
                if self._reset_requested.is_set():
                    self._reset_requested.clear()
                    self._reset_robot()
                    continue
                if self._start_requested.is_set():
                    with self._control_lock:
                        starting=self._start_requested.is_set()
                        if starting:
                            self._start_requested.clear()
                            self._running.set()
                    if starting:
                        self._run_segment()
                    continue
                self._ctx.policy.inference.pump_query()
                self._wake.wait(timeout=self._POLL_INTERVAL_S)
                self._wake.clear()
        finally:
            self._stopped.set()
            self._emit(RolloutEvent.STOPPED)


class SFTSession(InteractiveSession):
    def __init__(self,strategy,ctx,input_stream=None):
        super().__init__(strategy,ctx,input_stream=input_stream)
        self.controller=SFTController(strategy,ctx,on_event=self._on_event)

    def _handle_line(self, line):
        # Accept the operator's plain reset/start/stop as well as slash commands.
        if line.strip().lower() in ('reset', 'start', 'stop', 'help'):
            line = '/'+line.strip().lower()
        super()._handle_line(line)

    def _render_banner(self):
        return ('SFT 已回零并验证，保持使能；输入 /start 开始。\n'
                '每段到达 duration 后自动回零；/reset 回零后保持使能；/stop 回零后退出。\n'
                '回零失败会停止策略；反馈健康时保持姿态并阻止软件退出，等待现场处理。\n'
                '过温、电机故障或无法确认反馈时执行故障停机，不强制运动。\n'
                + self._render_help())

    def _on_event(self, event, payload=None):
        if event is RolloutEvent.SEGMENT_ENDED:
            self._print('本段到达时限，已自动回零并验证，保持使能。输入 /start 继续。')
        elif event is RolloutEvent.RESET_STARTED:
            self._print('已停止策略，正在执行 B601 回零并检查电机反馈……')
        elif event is RolloutEvent.RESET_DONE:
            self._print('回零验证成功，保持使能。输入 /start 开始下一段。')
        else:
            super()._on_event(event, payload)

    def run(self):
        # Do not use upstream process-wide logging.disable(WARNING): it also
        # silences file logs and the native safe_zero completion observer.
        with self._route_cadence_reports():
            self._print(self._render_banner())
            self._listener.start()
            try:
                self.controller.serve()
                if self.controller.failure_traceback:
                    raise RuntimeError(self.controller.failure_traceback)
            finally:
                self._listener.stop()


def validate_config(cfg):
    if cfg.robot.type != 'seeed_b601_rs_follower' or cfg.robot.port != 'can0' or cfg.robot.can_adapter != 'socketcan':
        raise ValueError('This SFT entry requires seeed_b601_rs_follower on socketcan/can0')
    if cfg.strategy.type != 'base' or cfg.inference.type not in ('sync', 'rtc') or cfg.teleop is not None:
        raise ValueError('This SFT entry supports base + sync/rtc without teleoperation')
    if not math.isfinite(cfg.duration) or cfg.duration <= 0:
        raise ValueError('A positive finite --duration is required')
    if not cfg.return_to_initial_position:
        raise ValueError('SFT shutdown homing cannot be disabled')


def run(cfg: RolloutConfig):
    from lerobot.rollout import context
    from lerobot.utils.utils import init_logging
    from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

    validate_config(cfg)
    require_hardware_available('policy_trial')
    init_logging()
    directory = runtime_runs_root(PROJECT_ROOT)/'sft'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
    journal = Journal(directory)
    handler = logging.FileHandler(directory/'runtime.log', encoding='utf-8')
    logging.getLogger().addHandler(handler)
    print(f'SFT 日志目录：{directory}', flush=True)
    made, ctx, strategy = [], None, None
    visualization_started = False
    signals = None
    def check_cancelled():
        if signals.shutdown_event.is_set():
            raise KeyboardInterrupt('SFT startup cancelled; experiment will not start')

    def factory(config, *, startup_reason='startup'):
        # A cancellation during slow model loading must not reconnect/enable.
        check_cancelled()
        if startup_reason=='pre_experiment':
            robot=make_follower(config,journal,lock_owned=True,startup_reason=startup_reason,
                registered_role='follower',operation='home')
        else:
            robot=make_policy_robot(config,journal,lock_owned=True,startup_reason=startup_reason)
        made.append(robot)
        return robot
    try:
        with control_locks(PROJECT_ROOT):
            try:
                signals = ShutdownSignals()
                event = LinkedEvent(signals.shutdown_event) if cfg.interactive else signals.shutdown_event
                journal('session_started', duration=cfg.duration, robot=cfg.robot.type,
                        calibration_dir=str(cfg.robot.calibration_dir))
                check_cancelled()
                if cfg.display_data:
                    init_visualization(cfg.display_mode, session_name='sft', ip=cfg.display_ip, port=cfg.display_port)
                    visualization_started = True
                check_cancelled()
                journal('experiment_preparation_started')
                print('前置回零、验证和停放完成，开始加载模型；实验连接后会再次验证回零。', flush=True)
                # Upstream has an initializer hook but no robot-factory parameter.
                # This override is scoped to context construction in this process.
                with patch.object(context, 'make_robot_from_config', factory):
                    ctx = context.build_rollout_context(
                        cfg, event)
                check_cancelled()
                strategy = SFTStrategy(cfg.strategy)
                strategy.setup(ctx)
                if cfg.interactive:
                    SFTSession(strategy, ctx).run()
                else:
                    strategy.run(ctx)
            except BaseException as exc:
                journal('session_failed', error=f'{type(exc).__name__}: {exc}')
                logging.exception('SFT session failed')
                raise
            finally:
                # Also cover exceptions after robot construction but before the
                # upstream context returns, including failed camera observations.
                try:
                    if strategy is not None:
                        strategy.teardown(ctx)
                finally:
                    for robot in made:
                        robot.disconnect()
                    if visualization_started:
                        shutdown_visualization(cfg.display_mode)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        journal.close()
        if signals is not None:
            signals.close()


def main():
    from evo_rlt.adapters.lerobot import register

    register()
    # Import upstream CLI's config registrations, but do not call its rollout.
    from lerobot.scripts import lerobot_rollout  # noqa: F401
    from lerobot.configs import parser
    from lerobot.utils.import_utils import register_third_party_plugins
    register_third_party_plugins()
    parser.wrap()(run)()


if __name__ == '__main__':
    raise SystemExit(main())
