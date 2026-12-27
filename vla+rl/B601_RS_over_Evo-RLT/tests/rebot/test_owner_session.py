"""Real lifecycle/process coordination with isolated, simulated device I/O."""
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest

from evo_rlt.adapters.lerobot.rebot.access import control_locks
from evo_rlt.adapters.lerobot.rebot.dual_session import (
    ArmOwner, DualArmSession, PairStopped, prehome_then_prepare,
)

pytestmark = pytest.mark.skipif(sys.platform != 'linux', reason='Linux flock, signals and seccomp required')


@pytest.fixture(autouse=True)
def isolated_shared_lock_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path/'home'))


def simulated_arm(spec, emit):
    """Import the production lifecycle only AFTER the kernel denies CAN I/O."""
    root = Path(__file__).resolve().parents[2]
    from tests.rebot import isolation as guard
    emit('isolation', **guard.isolate())
    from evo_rlt.adapters.lerobot.rebot.lifecycle import HomingLifecycle
    from evo_rlt.adapters.lerobot.rebot.feedback import MotorFeedbackError
    from evo_rlt.adapters.lerobot.rebot.home_geometry import B601HomeGeometry
    from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
    from evo_rlt.adapters.lerobot.rebot.native_homing import homing_deadline

    robot = NS(config=NS(port=spec.interface, can_adapter='socketcan',
        joint_directions=dict(zip(JOINTS, B601HomeGeometry().scale)),
        joint_limits={j:(-180.,180.) for j in JOINTS}), cameras={}, bus=None)
    options = spec.options
    if options.get('factory_error'):
        raise RuntimeError('SIMULATED construction failure')

    class Monitor:
        shutdown_only = False
        fault_kind = None
        def __init__(self, robot, event=None):
            pass
        def refresh_disabled(self):
            if options.get('hardware_fault_file') and Path(options['hardware_fault_file']).exists():
                raise MotorFeedbackError('SIMULATED distinct hardware fault after safe hold')
            return [0.]*7, {}
        def close(self):
            emit('sim_monitor_closed')

    def home(robot, monitor, event, result, phase):
        # The actual SIGALRM guard fails immediately in an ordinary thread.
        with homing_deadline(1.):
            emit('sim_native_home', phase=phase,
                 main_thread=threading.current_thread() is threading.main_thread())
            if options.get('delay_phase') == phase:
                time.sleep(.5)
            if phase == options.get('fail_home'):
                raise RuntimeError('SIMULATED healthy-feedback home failure')
            result.update(ok=True, zero_verified=True)

    life = robot.sft_home = HomingLifecycle(robot, emit, monitor_factory=Monitor, home=home)
    def connect():
        robot.bus = NS(close_bus=lambda: emit('sim_bus_closed'), close=lambda: None)
        robot.motors = {j:NS(disable=lambda j=j: emit('sim_disable', joint=j), close=lambda: None) for j in JOINTS}
        life.enabled = list(JOINTS)
        life.ready = True
        life.home('startup')
        if options.get('crash_after_connect'):
            def crash():
                time.sleep(.5)
                os._exit(23)  # Abrupt loss of a SIMULATED, kernel-isolated owner.
            threading.Thread(target=crash, daemon=True).start()
    robot.connect = connect
    robot.disconnect = life.disconnect
    robot.send_action = lambda action: life.send(lambda _: emit('sim_hold'), action)
    if options.get('wrong_port'):
        robot.config.port = 'can99'
    return robot


def owners(**leader_options):
    return [ArmOwner('follower', 'can0', simulated_arm),
            ArmOwner('leader', 'can1', simulated_arm, leader_options)]


def rows(directory, role):
    path = Path(directory)/(role+'.jsonl')
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [json.loads(line) for line in lines if line.endswith('}')]


def eventually(predicate, timeout=20.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    raise AssertionError('Timed out waiting for isolated worker evidence')


def session(tmp_path, specs=None, **kwargs):
    return DualArmSession(specs or owners(), project=tmp_path/'project', output_dir=tmp_path/'trace', **kwargs)


def assert_parked(trace):
    homes = [r for r in trace if r['event']=='home_verified' and r['reason']=='shutdown']
    disables = [r for r in trace if r['event']=='sim_disable']
    assert len(homes)==1 and len(disables)==7
    assert homes[0]['time'] <= min(r['time'] for r in disables)
    assert trace[-1]['event']=='owner_closed' and trace[-1]['ok']


def test_both_owners_use_main_thread_reset_and_verified_release(tmp_path):
    pair = session(tmp_path)
    with pair:
        assert pair.ready
        pair.reset()
        assert pair.ready
    pair.close()  # no repeat home/disable
    pids = set()
    for role in ('follower','leader'):
        trace = rows(pair.output_dir, role)
        pids.add(trace[0]['pid'])
        assert next(r for r in trace if r['event']=='isolation')['CAN_socket_probe']=='EPERM'
        homes = [r for r in trace if r['event']=='sim_native_home']
        assert [r['phase'] for r in homes]==['startup','reset','shutdown']
        assert all(r['main_thread'] for r in homes)
        assert_parked(trace)
    assert len(pids)==2 and os.getpid() not in pids
    with control_locks(pair.project):
        pass


@pytest.mark.parametrize('stop', ['cancel', signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT])
def test_cancel_and_repeated_signals_stop_both_owners(tmp_path, stop):
    pair = session(tmp_path)
    with pair:
        if stop=='cancel':
            pair.request_stop()
        else:
            os.kill(os.getpid(), stop)
            os.kill(os.getpid(), stop)
        assert not pair.ready
        with pytest.raises(PairStopped):
            pair.reset()
    for role in ('follower','leader'):
        assert_parked(rows(pair.output_dir, role))


def test_one_healthy_fault_hold_cannot_block_other_arm_parking(tmp_path):
    release = tmp_path/'injected_hardware_fault'
    pair = session(tmp_path, owners(fail_home='reset', hardware_fault_file=str(release)))
    observations = []
    pair.open()
    def observer():
        try:
            eventually(lambda: any(r['event']=='fault_holding' for r in rows(pair.output_dir,'leader')))
            eventually(lambda: any(r['event']=='owner_closed' for r in rows(pair.output_dir,'follower')))
            observations.append(not any(r['event']=='sim_disable' for r in rows(pair.output_dir,'leader')))
            observations.append(pair.processes['leader'].is_alive())
            with pytest.raises(RuntimeError, match='owned'):
                with control_locks(pair.project):
                    pass
            observations.append(True)
        finally:
            release.touch()  # ONLY a separate simulated hardware fault ends hold.
    watcher = threading.Thread(target=observer)
    watcher.start()
    with pytest.raises(PairStopped):
        pair.reset()
    watcher.join()
    assert observations==[True,True,True]
    assert_parked(rows(pair.output_dir,'follower'))
    trace = rows(pair.output_dir,'leader')
    assert next(i for i,r in enumerate(trace) if r['event']=='fault_holding') < next(i for i,r in enumerate(trace) if r['event']=='emergency_release')
    assert next(i for i,r in enumerate(trace) if r['event']=='emergency_release') < next(i for i,r in enumerate(trace) if r['event']=='sim_disable')


def test_startup_failure_prevents_model_loading_and_closes_peer(tmp_path):
    calls = []
    with pytest.raises(PairStopped):
        prehome_then_prepare(owners(factory_error=True), lambda: calls.append('model'),
                            project=tmp_path/'project', output_dir=tmp_path/'trace')
    assert calls==[]
    for role in ('follower','leader'):
        assert rows(tmp_path/'trace', role)[-1]['event']=='owner_closed'
    with control_locks(tmp_path/'project'):
        pass


def test_signal_to_one_owner_stops_and_parks_both(tmp_path):
    pair = session(tmp_path)
    with pair:
        os.kill(pair.processes['leader'].pid, signal.SIGTERM)
        eventually(pair.stop.is_set)
        assert not pair.ready
    for role in ('follower','leader'):
        assert_parked(rows(pair.output_dir,role))


def test_crashed_owner_stops_peer_even_when_parent_is_idle(tmp_path):
    pair = session(tmp_path, owners(crash_after_connect=True))
    pair.open()
    eventually(lambda: any(r['event']=='owner_closed' for r in rows(pair.output_dir,'follower')))
    assert not pair.ready
    with pytest.raises(PairStopped, match='unknown'):
        pair.close()
    assert_parked(rows(pair.output_dir,'follower'))


def test_factory_port_mismatch_rejected_before_motor_connect(tmp_path):
    pair = session(tmp_path, owners(wrong_port=True))
    with pytest.raises(PairStopped):
        pair.open()
    assert not any(r['event']=='sim_native_home' for r in rows(pair.output_dir,'leader'))


def test_spawn_failure_releases_session_lock(tmp_path):
    specs = owners()
    specs[1] = ArmOwner('leader','can1',lambda *_: None)  # deliberately unpicklable
    pair = session(tmp_path,specs)
    with pytest.raises((AttributeError, PairStopped)):
        pair.open()
    assert all(not p.is_alive() for p in pair.processes.values())
    with control_locks(pair.project):
        pass


def test_response_deadline_requests_cleanup_without_killing_workers(tmp_path):
    pair = session(tmp_path, owners(delay_phase='startup'), timeout_s=.001)
    with pytest.raises(PairStopped):
        pair.open()
    assert pair.closed and not pair.ready
    assert all(not p.is_alive() for p in pair.processes.values())


def test_prepare_runs_only_after_both_arms_parked(tmp_path):
    def prepare():
        for role in ('follower','leader'):
            assert_parked(rows(tmp_path/'trace',role))
        return 'loaded'
    assert prehome_then_prepare(owners(), prepare, project=tmp_path/'project', output_dir=tmp_path/'trace')=='loaded'


def test_model_error_occurs_after_hardware_cleanup(tmp_path):
    def prepare():
        raise ValueError('model failed')
    with pytest.raises(ValueError, match='model failed'):
        prehome_then_prepare(owners(), prepare, project=tmp_path/'project', output_dir=tmp_path/'trace')
    for role in ('follower','leader'):
        assert_parked(rows(tmp_path/'trace',role))


def test_signal_during_parking_prevents_model_loading(tmp_path):
    calls = []
    observed = []
    def cancel():
        eventually(lambda: any(r['event']=='sim_native_home' and r['phase']=='shutdown'
                               for r in rows(tmp_path/'trace','leader')))
        observed.append(True)
        os.kill(os.getpid(), signal.SIGINT)
    watcher = threading.Thread(target=cancel)
    watcher.start()
    with pytest.raises(PairStopped):
        prehome_then_prepare(owners(delay_phase='shutdown'), lambda: calls.append('model'),
                            project=tmp_path/'project', output_dir=tmp_path/'trace')
    watcher.join()
    assert observed==[True] and calls==[]
    for role in ('follower','leader'):
        assert_parked(rows(tmp_path/'trace',role))


def test_duplicate_bus_rejected_before_workers_or_files(tmp_path):
    with pytest.raises(ValueError):
        session(tmp_path, [ArmOwner('follower','can0',simulated_arm), ArmOwner('leader','can0',simulated_arm)])
    assert not (tmp_path/'trace').exists()


def test_parent_pipe_loss_enters_both_owner_cleanup(tmp_path):
    release = tmp_path/'injected_hardware_fault'
    pair = session(tmp_path, owners(fail_home='shutdown', hardware_fault_file=str(release)))
    pair.open()
    for connection in pair.connections.values():
        connection.close()
    pair.lease.__exit__(None,None,None)
    try:
        eventually(lambda: any(r['event']=='fault_holding' for r in rows(pair.output_dir,'leader')))
        eventually(lambda: any(r['event']=='owner_closed' for r in rows(pair.output_dir,'follower')))
        with pytest.raises(RuntimeError, match='owned'):
            with control_locks(pair.project):
                pass
        assert not any(r['event']=='sim_disable' for r in rows(pair.output_dir,'leader'))
    finally:
        release.touch()
        for process in pair.processes.values():
            process.join(20)
            assert not process.is_alive()
        for sig, handler in pair.previous_signals.items():
            signal.signal(sig,handler)
    # Parent gone: independent worker logs, not parent acknowledgements.
    trace = rows(pair.output_dir,'follower')
    assert any(r['event']=='home_verified' and r['reason']=='shutdown' for r in trace)
    assert len([r for r in trace if r['event']=='sim_disable'])==7
    with control_locks(pair.project):
        pass


@pytest.mark.parametrize('channel', ['can0','can1'])
def test_feedback_and_disabled_telemetry_use_selected_bus(monkeypatch, channel):
    from evo_rlt.adapters.lerobot.rebot.feedback import FeedbackMonitor
    from evo_rlt.adapters.lerobot.rebot.disabled_startup import StartupTelemetry
    captured = []
    class Bus:
        def __init__(self, **kw): captured.append(kw['channel'])
        def recv(self, timeout): time.sleep(.001)
        def shutdown(self): pass
    monkeypatch.setitem(sys.modules,'can',NS(Bus=Bus))
    robot = NS(config=NS(port=channel,can_adapter='socketcan'))
    monitor = FeedbackMonitor(robot)
    probe = StartupTelemetry(channel)
    monitor.close(); probe.close()
    assert captured==[channel,channel]


def test_feedback_rejects_other_host_ids_and_type24(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot.feedback import FeedbackMonitor
    class Bus:
        def __init__(self, **kw): pass
        def recv(self, timeout): time.sleep(.001)
        def shutdown(self): pass
    monkeypatch.setitem(sys.modules,'can',NS(Bus=Bus))
    monitor = FeedbackMonitor(NS(config=NS(port='can1',can_adapter='socketcan')))
    def frame(kind=2,mid=1,host=0xFD):
        return NS(arbitration_id=(kind<<24)|(mid<<8)|host, timestamp=time.time(),
                  is_rx=True, is_error_frame=False, is_extended_id=True, is_remote_frame=False,
                  dlc=8,data=bytes(8))
    try:
        for msg in (frame(host=0xFE), frame(mid=8), frame(kind=24)):
            monitor._receive(msg)
        assert monitor.latest=={}
        monitor._receive(frame())
        assert set(monitor.latest)=={1}
    finally:
        monitor.close()
