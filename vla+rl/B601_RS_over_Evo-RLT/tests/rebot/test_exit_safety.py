"""Failure injection uses fake motors only; no CAN connection or physical motion."""
import ast
import importlib.util
import signal
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import lifecycle as mod
from evo_rlt.adapters.lerobot.rebot.feedback import MotorFeedbackError, StaleFeedback
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.home_geometry import B601HomeGeometry
from .test_lifecycle import fixture_robot


@pytest.mark.parametrize('method', ['disable', 'disable_all', 'close', 'close_bus'])
def test_every_exposed_release_routes_to_verified_home(method):
    robot, calls = fixture_robot()
    proxy = mod.ReleaseGuard(NS(**{method:lambda: calls.append('raw_bypass')}), robot.sft_home)
    getattr(proxy, method)()
    assert 'raw_bypass' not in calls
    assert calls.index('home_verified') < calls.index('disable')


def test_healthy_failed_home_holds_without_release_until_real_fault(monkeypatch):
    robot, calls = fixture_robot()
    geometry = B601HomeGeometry()
    robot.config = NS(joint_directions=dict(zip(JOINTS, geometry.scale)),
                      joint_limits=dict(zip(JOINTS, geometry.config['driver_motor_limits_deg'])))
    robot.send_action = lambda action: calls.append('hold_action')
    reads = []
    def refresh():
        assert 'disable' not in calls and 'close' not in calls
        reads.append(True)
        if len(reads) == 5:
            raise MotorFeedbackError('injected CAN loss after healthy hold')
        return np.zeros(7), {}
    robot.sft_home.monitor_factory = lambda *a, **kw: NS(refresh_disabled=refresh,close=lambda: None)
    def fail(*args, **kwargs):
        raise ValueError('injected software error during home')
    robot.sft_home.home_impl = fail
    monkeypatch.setattr(mod.time, 'sleep', lambda _: None)
    with pytest.raises(mod.HomingFailed, match='CAN loss'):
        robot.disconnect()
    assert calls.count('home_requested') == 1
    assert calls.count('hold_action') >= 2
    assert calls.index('fault_holding') < calls.index('emergency_release') < calls.index('disable')
    assert len(reads) == 5


def test_software_error_in_hold_cannot_fall_through_to_disable(monkeypatch):
    robot, calls = fixture_robot()
    robot.sft_home.failure = 'injected homing error'
    attempts = []
    def hold():
        assert 'disable' not in calls
        attempts.append(True)
        if len(attempts) < 4:
            raise TypeError('injected software bug')
        raise MotorFeedbackError('injected real hardware fault to finish test')
    robot.sft_home._hold_after_failed_home = hold
    monkeypatch.setattr(mod.time, 'sleep', lambda _: None)
    with pytest.raises(mod.HomingFailed):
        robot.disconnect()
    assert len(attempts)==4 and calls.count('software_fault_exit_blocked')==3


@pytest.mark.parametrize('ending', ['can', 'temperature', 'physical_limit'])
def test_failed_home_drift_is_not_a_hardware_fault(monkeypatch, ending):
    robot, calls = fixture_robot()
    geometry = B601HomeGeometry()
    robot.config = NS(joint_directions=dict(zip(JOINTS, geometry.scale)),
                      joint_limits=dict(zip(JOINTS, geometry.config['driver_motor_limits_deg'])))
    targets = []
    robot.send_action = lambda action: targets.append(action.copy())
    reads = []
    def refresh():
        assert 'disable' not in calls
        reads.append(True)
        q = np.zeros(7)
        if len(reads) >= 3: q[0] = 8.  # Healthy external motion beyond old 2-degree threshold.
        if len(reads) == 8:
            if ending == 'can': raise MotorFeedbackError('injected CAN loss')
            if ending == 'temperature':
                from evo_rlt.adapters.lerobot.rebot.feedback import check_temperatures
                check_temperatures({'elbow_flex': 70.})
            if ending == 'physical_limit': q[0] = 1e6
        return q, {}
    robot.sft_home.monitor_factory = lambda *a, **kw: NS(refresh_disabled=refresh, close=lambda: None)
    def fail(*args, **kwargs): raise ValueError('injected home software failure')
    robot.sft_home.home_impl = fail
    monkeypatch.setattr(mod.time, 'sleep', lambda _: None)
    with pytest.raises(mod.HomingFailed): robot.disconnect()
    assert len(reads) == 8
    assert len(targets) == 6 and all(x == targets[0] for x in targets)
    assert calls.count('home_requested') == 1
    assert calls.count('fault_hold_excursion') == 1
    assert calls.index('fault_hold_excursion') < calls.index('emergency_release') < calls.index('disable')


def test_pending_worker_action_is_rejected_after_home_starts():
    robot, calls = fixture_robot()
    life = robot.sft_home
    started = threading.Event()
    raw_lock = life.lock
    class ObservedLock:
        def __enter__(self):
            if threading.get_ident()!=life.owner: started.set()
            raw_lock.acquire()
        def __exit__(self,*_):raw_lock.release()
    life.lock = ObservedLock()
    failures = []
    def worker():
        try:
            life.send(lambda action: calls.append('stale_policy_action'), {})
        except mod.CommandRejected:
            failures.append(True)
    with life.lock:
        thread = threading.Thread(target=worker)
        thread.start()
        assert started.wait(1)
        life.home('reset')
    thread.join(1)
    assert failures and 'stale_policy_action' not in calls


def test_worker_cannot_release_motors():
    robot, calls = fixture_robot()
    errors = []
    def worker():
        try: robot.disconnect()
        except mod.HomingFailed: errors.append(True)
    t=threading.Thread(target=worker);t.start();t.join(1)
    assert errors and 'disable' not in calls
    assert robot.sft_home.policy_blocked
    robot.disconnect()
    assert calls.index('home_verified') < calls.index('disable')


def test_recovered_stale_feedback_is_shutdown_only():
    robot, calls = fixture_robot()
    monitor = NS(fault_kind='stale', error='late sample', shutdown_only=False)
    def recover(**kwargs):
        calls.append('feedback_recovered')
        monitor.shutdown_only = True
    monitor.recover_for_shutdown = recover
    robot.sft_home.monitor = monitor
    robot.sft_home.home('reset')
    assert calls.index('feedback_recovered') < calls.index('home:reset')
    assert robot.sft_home.policy_blocked


def test_emergency_latch_does_not_force_automatic_motion():
    robot, calls=fixture_robot()
    robot._emergency_disable_requested=True
    with pytest.raises(mod.HomingFailed): robot.disconnect()
    assert 'home:shutdown' not in calls and 'disable' in calls
    assert 'home_verified' not in calls


def test_missing_or_inhibited_status_prevents_hardware_access(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import access
    monkeypatch.setattr(access,'PROJECT_ROOT',tmp_path)
    with pytest.raises(RuntimeError,match='Missing'): access.require_hardware_available()
    p=tmp_path/'configs/hardware/b601_execution_inhibit.json';p.parent.mkdir(parents=True)
    p.write_text('{"inhibited":true,"reason":"damaged gripper"}')
    with pytest.raises(RuntimeError,match='damaged gripper'): access.require_hardware_available()
    p.write_text('{"inhibited":false}')
    access.require_hardware_available()


@pytest.mark.parametrize('count',[1,2,5])
def test_repeated_signals_request_cleanup_without_systemexit(count):
    from evo_rlt.adapters.lerobot.rebot.signals import ShutdownSignals, protect_cleanup
    original=signal.getsignal(signal.SIGINT)
    handler=ShutdownSignals()
    try:
        for _ in range(count): signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        assert handler.shutdown_event.is_set()
        with protect_cleanup():
            for _ in range(count): signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        assert signal.getsignal(signal.SIGINT)==handler.request
    finally:handler.close()
    assert signal.getsignal(signal.SIGINT)==original


def test_calibration_configure_and_motor_zero_changes_are_rejected(tmp_path):
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    robot=mod.make_follower(plugin.SeeedB601RSFollowerConfig(id='offline',port='can0',calibration_dir=tmp_path,cameras={}),lambda *a,**kw:None)
    for function in (robot.calibrate,robot.configure):
        with pytest.raises(mod.CommandRejected):function()
    proxy=mod.ReleaseGuard(NS(set_zero_position=lambda:pytest.fail('zero changed')),robot.sft_home)
    with pytest.raises(mod.CommandRejected):proxy.set_zero_position()
    assert robot.bus is None


def test_signal_during_reset_is_delivered_after_verified_home():
    from evo_rlt.adapters.lerobot.rebot.signals import ShutdownSignals
    robot,calls=fixture_robot()
    handler=ShutdownSignals()
    original=robot.sft_home.home_impl
    def home(*args,**kwargs):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        assert not handler.shutdown_event.is_set()
        original(*args,**kwargs)
    robot.sft_home.home_impl=home
    try:
        robot.sft_home.home('reset')
        assert handler.shutdown_event.is_set() and 'home_verified' in calls
        assert 'disable' not in calls
    finally:handler.close()


def test_record_hardware_cleanup_precedes_every_other_finalizer():
    # Inspect the real outer finally body without importing any policy models.
    root=Path(__file__).resolve().parents[2]
    tree=ast.parse((root/'src/evo_rlt/adapters/lerobot/record/backend.py').read_text())
    record=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='record')
    outer=next(n for n in record.body if isinstance(n,ast.Try) and n.finalbody)
    first=outer.finalbody[0]
    assert isinstance(first,ast.Expr) and isinstance(first.value,ast.Call)
    assert ast.unparse(first.value.func)=='session.quiesce'




@pytest.mark.parametrize('fail_at', [None,1,2,3,4,5,6,7,'camera','last_hold','signal'])
@pytest.mark.parametrize('port,role', [('can0',None), ('can1','leader')])
def test_real_follower_startup_tracks_enables_and_camera_failure(monkeypatch,tmp_path,fail_at,port,role):
    plugin=pytest.importorskip('lerobot_robot_seeed_b601')
    import motorbridge
    from evo_rlt.adapters.lerobot.rebot import access
    from contextlib import nullcontext
    monkeypatch.setattr(access,'require_hardware_available',lambda *a:None)
    monkeypatch.setattr(access,'control_locks',lambda:nullcontext())
    calls=[]
    from evo_rlt.adapters.lerobot.rebot import registered_arm
    def identity(config, selected, **kwargs):
        assert selected == role and config.port == port
        calls.append('identity_verified')
        return {'interface':port, 'calibration_sha256':'offline'}
    monkeypatch.setattr(registered_arm,'verify_config',identity)
    from evo_rlt.adapters.lerobot.rebot import disabled_startup
    monkeypatch.setattr(disabled_startup, 'prepare_disabled_startup', lambda life: calls.append('disabled_preflight'))
    class Bus:
        def close_bus(self):calls.append('close_bus')
        def close(self):calls.append('bus_close')
    def controller(**kw):
        assert kw['channel'] == port
        if role is not None: assert 'identity_verified' in calls
        return Bus()
    monkeypatch.setattr(motorbridge,'Controller',controller)
    class Motor:
        def __init__(self,n):self.n=n
        def enable(self):
            calls.append(('enable',self.n))
            assert 'disabled_preflight' in calls
            assert 'hold' in calls
            if fail_at==self.n:raise RuntimeError('injected enable failure')
            if fail_at=='signal' and self.n==2:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        def disable(self):calls.append(('disable',self.n))
        def close(self):pass
        def robstride_get_param_i8(self,*_):return 0
        def robstride_get_param_f32(self,*_):return 0.
    def send(self,action):
        calls.append('hold')
        if fail_at=='last_hold' and ('enable',7) in calls:
            raise RuntimeError('injected final hold send failure')
        return {j+'.pos':action[j+'.pos']*self.config.joint_directions[j] for j in JOINTS}
    monkeypatch.setattr(plugin.SeeedB601RSFollower,'send_action',send)
    robot=mod.make_follower(plugin.SeeedB601RSFollowerConfig(id='offline',port=port,calibration_dir=tmp_path,cameras={}),lambda kind,**kw:calls.append(kind),registered_role=role)
    robot.calibration={'existing':True}
    robot._build_gravity_pairing=lambda:None
    robot._add_motors_to_bus=lambda:setattr(robot,'motors',{j:Motor(i+1) for i,j in enumerate(JOINTS)})
    robot.sft_home.monitor_factory=lambda *a,**kw:NS(refresh_disabled=lambda:(np.zeros(7),{}),close=lambda:None)
    def home(robot,monitor,event,result,*,phase):
        calls.append('home:'+phase);result.update(ok=True,zero_verified=True)
    robot.sft_home.home_impl=home
    if fail_at=='camera':
        def camera_connect():raise RuntimeError('injected camera failure')
        robot.cameras={'broken':NS(is_connected=False,connect=camera_connect)}
    from evo_rlt.adapters.lerobot.rebot.signals import stop_signals
    with stop_signals():
        if fail_at is None:
            robot.connect();robot.disconnect()
        else:
            with pytest.raises((RuntimeError,mod.HomingFailed,KeyboardInterrupt)):robot.connect()
    attempted=[n for method,n in (c for c in calls if isinstance(c,tuple)) if method=='enable']
    disabled=[n for method,n in (c for c in calls if isinstance(c,tuple)) if method=='disable']
    assert disabled==list(reversed(attempted))
    if fail_at is None or fail_at in ('camera','last_hold','signal'):
        assert calls.index('home:shutdown') < calls.index(('disable',7))
    else:
        assert 'home:startup' not in calls and 'home:shutdown' not in calls
    assert robot.bus is None


def test_measured_hold_refuses_silent_clipping():
    geometry=B601HomeGeometry()
    robot=NS(config=NS(joint_directions=dict(zip(JOINTS,geometry.scale)),
                      joint_limits=dict(zip(JOINTS,geometry.config['driver_motor_limits_deg']))))
    target=np.zeros(7);target[6]=60.
    action=mod.measured_hold_action(robot,target)
    assert action['gripper.pos']==10.
    target[0]=1e6
    with pytest.raises(MotorFeedbackError):mod.measured_hold_action(robot,target)


def test_out_of_range_gripper_reports_measured_value_without_changing_limits():
    geometry=B601HomeGeometry()
    robot=NS(config=NS(joint_directions=dict(zip(JOINTS,geometry.scale)),
                      joint_limits=dict(zip(JOINTS,geometry.config['driver_motor_limits_deg']))))
    target=np.zeros(7);target[6]=-8.36
    before=list(robot.config.joint_limits['gripper'])
    with pytest.raises(MotorFeedbackError,match=r'gripper=-8.360deg outside \[0.000, 270.000\]deg'):
        mod.measured_hold_action(robot,target)
    assert robot.config.joint_limits['gripper']==before


def test_measured_hold_accepts_only_the_encoder_half_step_at_zero():
    from evo_rlt.adapters.lerobot.rebot.driver_limits import ENCODER_POSITION_HALF_STEP_DEG
    geometry=B601HomeGeometry()
    robot=NS(config=NS(joint_directions=dict(zip(JOINTS,geometry.scale)),
                      joint_limits=dict(zip(JOINTS,geometry.config['driver_motor_limits_deg']))))
    target=np.zeros(7);target[6]=-ENCODER_POSITION_HALF_STEP_DEG
    assert mod.measured_hold_action(robot,target)['gripper.pos']==0.
    target[6]=-ENCODER_POSITION_HALF_STEP_DEG-.001
    with pytest.raises(MotorFeedbackError):mod.measured_hold_action(robot,target)
