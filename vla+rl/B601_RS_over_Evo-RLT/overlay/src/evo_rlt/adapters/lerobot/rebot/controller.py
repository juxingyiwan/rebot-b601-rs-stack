"""Opt-in native recorder bridge. Motor I/O remains in two guarded owner processes.

The parent owns cameras/policy only. A parked episode releases both arms AFTER
verified native homing; data saving and label prompts never keep them suspended.
"""
from dataclasses import replace
import json
from pathlib import Path
import time


from evo_rlt.adapters.lerobot.rebot.access import PROJECT_ROOT
from evo_rlt.adapters.lerobot.rebot.dual_session import ArmOwner, DualArmSession, PairStopped
from evo_rlt.adapters.lerobot.rebot.dual_control import (
    B601ArmRuntime, DriverGravity, DualRebotControl, KEYS, ManualProfile, physical_to_action,
)
from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
from evo_rlt.adapters.lerobot.rebot.policy_frame import PolicyFrame, load_policy_frame


def load_manual_profile(path):
    """No generic gains: the profile must belong to this registered leader."""
    if path is None:
        return None
    source = Path(path).resolve()
    if not source.is_relative_to(PROJECT_ROOT.resolve()):
        raise ValueError('Manual profile must be a project asset')
    data = json.loads(source.read_text())
    from .guidance import SCHEMA
    if data.get('schema')==SCHEMA:
        from .guidance_profile import load_commissioned
        return load_commissioned(source)
    arm = registration('leader')
    if (data.get('schema') != 'evo-rlt.b601-manual-profile.v2'
            or data.get('backend') != 'seeed_native'
            or data.get('native_total_torque_bound_verified') is not True
            or data.get('commissioned') is not True
            or data.get('motor_identities') != arm['motor_identities']
            or data.get('calibration_sha256') != arm['calibration_sha256']):
        raise ValueError('Manual profile is not commissioned for the registered leader')
    frame=load_policy_frame()
    if frame.reference_sha256 is not None and data.get('zero_reference_sha256')!=frame.reference_sha256:
        raise ValueError('Manual profile must be commissioned for the current encoder-zero reference')
    return ManualProfile.from_dict(data)


def live_owner(spec, emit, stop):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from evo_rlt.adapters.lerobot.rebot.lifecycle import make_follower
    from .thermal_policy import START_UPPER_EXCLUSIVE_C
    arm = registration(spec.role)
    config = SeeedB601RSFollowerConfig(id=arm['robot_id'], port=arm['interface'],
        can_adapter='socketcan', calibration_dir=arm['calibration'].parent, cameras={})
    return make_follower(config, emit, lock_owned=True, registered_role=spec.role,
                         stop_event=stop, startup_reason='dual_record_startup',
                         startup_temperature_limit_c=(START_UPPER_EXCLUSIVE_C if (spec.options.get('manual_parameters') or {}).get('schema')
                             =='evo-rlt.b601-deflection-profile.v3' else None))


def live_runtime(robot, spec):
    if spec.role == 'leader' and spec.options.get('manual_parameters') is not None:
        from .leader import LeaderRuntime
        from .manual import verify_model
        parameters = spec.options['manual_parameters']
        from .guidance import SCHEMA
        if parameters.get('schema')==SCHEMA:
            from .guidance_profile import load_commissioned
            from .guidance_leader import DeflectionLeaderRuntime
            parameters=load_commissioned(parameters['profile_path'])
            frame=verify_model(robot.config,parameters,role=spec.role)
            return DeflectionLeaderRuntime(robot,spec.role,trial=parameters,
                gravity=DriverGravity(robot,frame=frame))
        frame = verify_model(robot.config, parameters, role=spec.role)
        return LeaderRuntime(robot, spec.role, trial=parameters, gravity=DriverGravity(robot, frame=frame))
    return B601ArmRuntime(robot, spec.role)


class PairController:
    def __init__(self, owners, cameras, output_dir, *, manual_enabled=False,
                 session_factory=DualArmSession, control_factory=DualRebotControl,
                 policy_frame=None, policy_sync_leader=True):
        self.owners, self.cameras = tuple(owners), cameras
        self.output_dir = Path(output_dir)
        self.manual_enabled = manual_enabled
        self.session_factory, self.control_factory = session_factory, control_factory
        self.session = self.control = None
        self.prepared = self.closed = self.cancelled = False
        self.generation = 0
        self.command_journal = None
        self.policy_frame = PolicyFrame() if policy_frame is None else policy_frame
        self.policy_sync_leader = bool(policy_sync_leader)

    @property
    def connected(self):
        return self.session is not None and self.session.ready and not self.session.closed

    def _new_session(self, owners, phase):
        self.generation += 1
        return self.session_factory(owners, output_dir=self.output_dir/f'{self.generation:03d}_{phase}')

    def prepare(self):
        if self.prepared or self.closed:
            raise RuntimeError('Pair preparation may run only once')
        self.output_dir.mkdir(parents=True,exist_ok=True)
        (self.output_dir/'coordinates.json').write_text(json.dumps(self.policy_frame.summary(),indent=2)+'\n')
        for camera in self.cameras.values():
            camera.connect()
        self.prepared = True

    def connect(self):
        if self.connected:
            return
        if not self.prepared or self.closed or self.cancelled:
            raise PairStopped('Pair is not prepared or has been cancelled')
        self.session = self._new_session(self.owners, 'record')
        self.session.open()
        kwargs = dict(event=self._command_event, alignment_tolerance_deg=[5.]*7)
        if self.control_factory is DualRebotControl or not self.policy_sync_leader:
            kwargs['policy_sync_leader'] = self.policy_sync_leader
        self.control = self.control_factory(self.session, **kwargs)
        self.snapshots()  # Arm watchdogs before callbacks, UI setup or video initialization.

    def _command_event(self, kind, **fields):
        # Parent records original policy targets before dispatch, including
        # values rejected before either owner can commit an action.
        if self.command_journal is None:
            self.command_journal = (self.output_dir/'commands.jsonl').open(
                'x', encoding='utf-8', buffering=1)
        self.command_journal.write(json.dumps(dict(time=time.time(), event=kind,
            generation=self.generation, **fields), default=str)+'\n')

    def park(self):
        if self.session is not None:
            session = self.session
            session.close()  # Both home before either process may release its lease.
            self.cancelled = self.cancelled or session.cancelled or bool(session.errors)
            self.session = self.control = None
        if self.cancelled:
            raise PairStopped('Recording cancelled; both owners entered homing cleanup')

    def close(self):
        if self.closed:
            return
        try:
            self.park()
        finally:
            # If homing is blocked, park never returns: camera cleanup cannot release motors.
            self.closed = True
            if self.command_journal is not None:
                self.command_journal.close()
            for camera in self.cameras.values():
                if camera.is_connected:
                    camera.disconnect()

    def warmup_observation(self):
        if not self.prepared or self.connected:
            raise RuntimeError('Warmup requires the arms to be parked')
        # Synthetic zero state is ONLY for discarded inference warmup, never recording.
        return {**dict(zip(KEYS,self.policy_frame.observation([0.]*7))),
                **{k: c.async_read() for k,c in self.cameras.items()}}

    def snapshots(self):
        if not self.connected:
            raise PairStopped('No active dual recording session')
        return self.control._guarded(self.control._snapshots)

    def observation(self):
        snapshots = self.snapshots()
        return {**dict(zip(KEYS, self.policy_frame.observation(snapshots['follower']['physical']))),
                **{k: c.async_read() for k,c in self.cameras.items()}}

    def action(self):
        if self.control is not None and self.control.mode == 'manual':
            return self.policy_frame.from_hardware_action(self.control.get_action())
        # Native loop polls teleop in policy mode too: read-only, never switch modes.
        return self.policy_frame.from_hardware_action(physical_to_action(self.snapshots()['leader']['physical']))

    def send(self, action):
        if not self.connected:
            raise PairStopped('No active dual recording session')
        try:
            hardware_action=self.policy_frame.to_hardware_action(action)
            if self.control.mode == 'manual':
                sent=self.control.send_manual_action(hardware_action)
            else:
                sent=self.control.send_role_action('follower', hardware_action)
            return self.policy_frame.from_hardware_action(sent)
        except BaseException as exc:
            self.session.request_stop()
            try:
                self._command_event('command_failed', error=f'{type(exc).__name__}: {exc}',
                                    requested_action_repr=repr(action))
            except Exception:
                pass  # Diagnostic I/O cannot replace the original exception.
            raise

    def set_manual(self, enabled):
        if enabled and not self.manual_enabled:
            raise RuntimeError('Manual intervention requires a commissioned leader profile')
        if self.control is None:
            if enabled:
                raise PairStopped('Cannot enter manual mode while parked')
            return
        previous = self.control.mode
        try:
            self.control.set_manual_control(enabled)
        except BaseException as exc:
            self._command_event('manual_switch_failed', enabled=enabled,
                                error=f'{type(exc).__name__}: {exc}')
            raise
        if self.control.mode != previous:
            print('[接管就绪] 主臂输入 → 从臂；策略输出已停用。' if enabled else
                  '[交回就绪] 位置控制恢复；框架将清空旧动作并重新观测。', flush=True)

    def send_policy(self, action):
        if not self.connected:
            raise PairStopped('No active session')
        sent = self.control.send_policy_action(self.policy_frame.to_hardware_action(action))
        return self.policy_frame.from_hardware_action(sent)

    def feedback(self, feedback):
        if not self.connected:
            raise PairStopped('No active session')
        sent = self.control.send_role_action('leader', self.policy_frame.to_hardware_action(feedback))
        return self.policy_frame.from_hardware_action(sent)
