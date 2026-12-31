"""Explicit empty-jaw short recorder commissioning, production stays inhibited.

Reuse the physically tested probe owners and the unmodified native recorder.
This scope cannot be selected through the ordinary production record entry.
"""
from functools import partial
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
import numpy as np

from .access import PROJECT_ROOT,require_hardware_available
from .controller import PairController
from .dual_control import DualRebotControl,POSITION_TRACKING_LIMIT_DEG
from .dual_session import ArmOwner,PairStopped
from .handoff_probe import HandoffScope,runtime_factory
from .lifecycle import CommandRejected,ThermalReturnRequired
from .feedback import MotorFeedbackError
from .thermal_policy import START_UPPER_EXCLUSIVE_C,AUTO_HOME_C,DRIVER_DISABLE_C
from .registered_arm import registration
from .session import RebotSession,_PolicyDispatcher


def trial_limits(seconds):
    if type(seconds) not in (int,float) or not np.isfinite(seconds) or seconds<=0:
        raise ValueError('Recording trial requires positive finite seconds')
    return dict(episode_seconds=float(seconds),owner_scope_seconds=None,max_command_speed_deg_s=None,
        handoff_alignment_tolerance_deg=[10.]*6+[30.],handoff_alignment_settle_max_s=.2,
        position_tracking_error_limit_deg=list(POSITION_TRACKING_LIMIT_DEG),
        startup_max_c=START_UPPER_EXCLUSIVE_C,startup_limit_exclusive=True,
        soft_temperature_c=AUTO_HOME_C,hard_temperature_c=DRIVER_DISABLE_C,automatic_thermal_home=True,
        empty_grippers_required=False,production_gate_changed=True,training_eligible=True)


class RecordingTrialScope(HandoffScope):
    def bind(self,**kwargs):
        if kwargs!=dict(hand_guidance=True,start_at_zero=True,free_range=True,gripper_guidance=True):
            raise CommandRejected('Recording trial requires the accepted zero/free/empty-jaw scope')
        super().bind(**kwargs)
        self.deadline=float('inf')


def owner_factory(spec,emit,stop):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .lifecycle import make_follower
    arm=registration(spec.role)
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port=arm['interface'],can_adapter='socketcan',
        calibration_dir=arm['calibration'].parent,cameras={})
    return make_follower(cfg,emit,registered_role=spec.role,lock_owned=True,stop_event=stop,
        operation='recording_trial',startup_reason='recording_trial',startup_temperature_limit_c=START_UPPER_EXCLUSIVE_C)


def terminal_fd():
    try:
        fd=sys.stdin.fileno()
        if not os.isatty(fd):raise ValueError('stdin is not a terminal')
        termios.tcgetattr(fd)
        return fd
    except (AttributeError,OSError,ValueError,termios.error) as exc:
        raise RuntimeError('Recording trial confirmations need a focused interactive terminal (ssh -t)') from exc


def confirm_enter(message,heartbeat=None):
    fd=terminal_fd();termios.tcflush(fd,termios.TCIFLUSH)
    print(message+' [按 Enter 确认]',flush=True)
    while True:
        if heartbeat is not None:heartbeat()
        if select.select([fd],[],[],.1)[0]:
            data=os.read(fd,1024)
            if not data:raise RuntimeError('Terminal disconnected during hands-clear confirmation')
            if b'\n' in data or b'\r' in data:return


class TrialControl(DualRebotControl):
    def __init__(self,*args,on_fault=None,**kwargs):
        super().__init__(*args,**kwargs);self.on_fault=on_fault

    def _snapshots(self):
        rows=super()._snapshots()
        try:temperatures=np.asarray([s['health']['temperature_max'] for s in rows.values()],dtype=float)
        except (KeyError,TypeError,ValueError) as exc:raise CommandRejected('Missing/invalid recording-trial temperature feedback') from exc
        if not np.isfinite(temperatures).all():raise CommandRejected('Nonfinite recording-trial temperature feedback')
        return rows

    def _guarded(self,operation):
        try:return operation()
        except ThermalReturnRequired as exc:
            self._automatic_thermal_return(exc)
            raise
        except MotorFeedbackError:
            self.session.request_stop()
            raise
        except BaseException as exc:
            # Capture/acknowledge before shared stop, while owner RPCs still work.
            try:
                if self.on_fault is not None and self.session.ready:self.on_fault(exc)
            finally:self.session.request_stop()
            raise


class TrialController(PairController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.return_authorized=False;self.capture_in_progress=False
        self.control_factory=partial(TrialControl,max_speed_deg_s=None,on_fault=self.capture_for_home)

    def connect(self):
        if self.connected:return
        self.return_authorized=False
        super().connect()

    def capture_for_home(self,reason='recording finished'):
        if self.return_authorized or self.capture_in_progress or not self.connected or self.control is None or not self.session.ready:return
        self.capture_in_progress=True
        try:
            self._command_event('trial_capture_requested',reason=reason)
            self.session.runtime_exchange('capture_hold',{r:dict(reason=None if reason=='recording finished' else reason) for r in ('leader','follower')})
            deadline=time.monotonic()+10.
            def heartbeat():
                if not self.session.ready:raise PairStopped('Owner fault during trial return; inspect owner logs')
                rows=self.session.runtime_exchange('snapshot')
                temperatures=[s.get('health',{}).get('temperature_max',0.) for s in rows.values()]
                if max(temperatures)>=DRIVER_DISABLE_C:
                    raise MotorFeedbackError('Driver disable temperature during return confirmation')
                if max(temperatures)>=AUTO_HOME_C or any(s.get('thermal_return_requested') for s in rows.values()):
                    exc=ThermalReturnRequired('Thermal return while waiting for terminal confirmation')
                    self.control._automatic_thermal_return(exc)
                    raise exc
                return rows
            while True:
                rows=heartbeat()
                if rows['leader'].get('hold_ready'):break
                if time.monotonic()>deadline:raise CommandRejected('Trial capture did not settle; automatic home refused')
                time.sleep(.05)
            confirm_enter('Confirm hands clear before returning home', heartbeat=heartbeat)
            self.session.runtime_exchange('authorize_home')
            self.return_authorized=True
            self._command_event('trial_operator_home_confirmed',reason=reason,source='terminal_enter')
        finally:self.capture_in_progress=False

    def park(self):
        # Prehome has no runtime/control and remains the original native path.
        if self.control is not None and self.connected:self.capture_for_home()
        super().park()


class TrialSession(RebotSession):
    def __init__(self,robot_config,teleop_config,*,calibration_run,episode_seconds=60.,output_dir=None):
        from evo_rlt.adapters.lerobot.embodiment import RecordingSession
        from lerobot.cameras.utils import make_cameras_from_configs
        from lerobot.robots.utils import make_robot_from_config
        from lerobot.teleoperators.utils import make_teleoperator_from_config
        from .guidance_profile import read_profile,qualify
        from .handoff_probe import PROFILE
        from .policy_frame import load_policy_frame
        self.limits=trial_limits(episode_seconds)
        source=Path(calibration_run)
        if not source.is_absolute():source=PROJECT_ROOT/source
        if source.resolve().parent!=PROJECT_ROOT/'runs/rebot_gravity_manual':
            raise ValueError('Trial requires a same-project calibration run')
        data=read_profile(PROFILE);data['calibration_run']=str(source.relative_to(PROJECT_ROOT));qualified=qualify(data)
        options=dict(calibration_run=data['calibration_run'],hand_guidance=True,start_at_zero=True,
            free_range=True,gripper_guidance=True)
        owners=[ArmOwner(r,registration(r)['interface'],owner_factory,runtime_factory=runtime_factory,
            factory_receives_stop=True,options=options) for r in ('follower','leader')]
        directory=Path(output_dir) if output_dir else PROJECT_ROOT/'runs/rebot_record_trial'/str(time.time_ns())/'control'
        cameras=make_cameras_from_configs(robot_config.cameras)
        self.controller=TrialController(owners,cameras,directory,manual_enabled=True,policy_frame=load_policy_frame())
        self.policy_dispatcher=_PolicyDispatcher(self.controller);self.diagnostics_dir=directory
        self.qualified_calibration=qualified
        robot=make_robot_from_config(robot_config);teleop=make_teleoperator_from_config(teleop_config)
        robot._session=teleop._session=self
        RecordingSession.__init__(self,robot,teleop)

    def prepare(self):
        require_hardware_available('recording_trial')
        self.controller.prepare()

    def data_context(self):
        return dict(super().data_context(),recording_trial=self.limits,
            training_eligible=True,qualified_calibration=self.qualified_calibration)


def make_session(robot_config,teleop_config,**options):
    return TrialSession(robot_config,teleop_config,**options)
