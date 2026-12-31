"""Dual B601 owner coordinator with optional bounded runtime control.

Each factory must construct (not connect) a managed robot with ``sft_home``.
Only its spawned owner's main thread may touch that robot. Runtime control is
opt-in via a factory; this module does not register a live experiment entry.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import logging
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.reduction import DupFd
import os
from pathlib import Path
import re
import signal
import threading
import time
from typing import Callable

from .access import PROJECT_ROOT, control_locks, runtime_runs_root
from .signals import SIGNALS, protect_cleanup


class PairStopped(RuntimeError):
    pass


@dataclass(frozen=True)
class ArmOwner:
    role: str
    interface: str
    factory: Callable
    options: dict = field(default_factory=dict)
    runtime_factory: Callable | None = None
    factory_receives_stop: bool = False


def _receive_lock(handle):
    return handle.detach()


class _InheritedLock:
    """Transfer the same flock open-file description through spawn.

    Serialization happens inside Process.start(), avoiding resource-sharer
    background duplicates which could keep a failed startup's lease forever.
    """
    def __init__(self, fd):
        self.fd = fd

    def __reduce__(self):
        return _receive_lock, (DupFd(self.fd),)


def _owner(spec, connection, stop, locks, log_path):
    robot = None
    runtime = None
    last_command = None
    next_tick = 0.
    error = None
    journal = None

    def emit(kind, **fields):
        # Notify the other owner BEFORE any diagnostic I/O or persistent hold.
        if kind in ('home_failed', 'fault_hold_requested', 'motor_feedback_fault',
                    'emergency_release', 'software_fault_exit_blocked'):
            stop.set()
        if journal is not None:
            try:
                record = dict(fields)
                # Lifecycle identity events carry role/interface too. Passing
                # these twice to dict(...) used to silently drop the event.
                record.update(time=time.time(), role=spec.role, interface=spec.interface,
                              pid=os.getpid(), event=kind)
                journal.write(json.dumps(record, default=str)+'\n')
            except Exception:
                pass

    def reply(**fields):
        try:
            connection.send(fields)
        except (BrokenPipeError, EOFError, OSError):
            stop.set()

    for sig in SIGNALS:
        signal.signal(sig, lambda *_: stop.set())
    try:
        journal = Path(log_path).open('x', encoding='utf-8', buffering=1)
        emit('owner_started', main_thread=threading.current_thread() is threading.main_thread())
        command_timeout = float(spec.options.get('command_timeout_s', 3.))
        if not .5 <= command_timeout <= 10.:
            raise ValueError('Runtime command timeout must be between 0.5 and 10 seconds')
        # Parent dispatches connect only after BOTH processes have started.
        while not stop.is_set():
            if runtime is not None:
                if last_command is not None and time.monotonic()-last_command > command_timeout:
                    raise PairStopped('Runtime command heartbeat expired; homing both arms')
                if time.monotonic() >= next_tick:
                    from .native_homing import homing_deadline
                    with homing_deadline(.4):
                        runtime.tick()
                    next_tick = time.monotonic()+.02
            if not connection.poll(.005 if runtime is not None else .02):
                continue
            request = connection.recv()  # EOF => parent lost; enter cleanup.
            if stop.is_set():
                break
            operation, seq = request['operation'], request['seq']
            result = None
            if operation == 'connect' and robot is None:
                robot = (spec.factory(spec, emit, stop) if spec.factory_receives_stop
                         else spec.factory(spec, emit))
                if robot.config.port != spec.interface or not hasattr(robot, 'sft_home'):
                    raise RuntimeError('Owner factory returned the wrong interface or unmanaged robot')
                if stop.is_set():
                    break
                robot.connect()
                if spec.runtime_factory is not None:
                    runtime = spec.runtime_factory(robot, spec)
            elif operation == 'reset' and robot is not None:
                robot.sft_home.home('reset')
                if runtime is not None:
                    runtime.after_reset()
                    # The peer may need the full bounded home duration.
                    # Runtime heartbeat re-arms on the next control request.
                    last_command = None
            elif operation.startswith('runtime:') and runtime is not None:
                name = operation.removeprefix('runtime:')
                if name not in ('snapshot', 'prepare', 'commit','capture_hold','authorize_home'):
                    raise RuntimeError('Unknown runtime operation: '+name)
                from .native_homing import homing_deadline
                with homing_deadline(.4):
                    result = getattr(runtime, name)(**request.get('payload', {}))
                last_command = time.monotonic()
            else:
                raise RuntimeError('Invalid dual-arm lifecycle command: '+operation)
            reply(seq=seq, ok=True, result=result)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        stop.set()
        emit('owner_failed', error=error)
    finally:
        # Never terminate a peer or put an arbitrary timeout around disconnect:
        # its existing healthy-failure hold must retain torque AND the lease.
        if robot is not None:
            try:
                # The deflection adapter must transfer its spring+gravity
                # support before the lifecycle switches to native home/hold.
                if runtime is not None and hasattr(runtime,'prepare_shutdown'):
                    try:
                        runtime.prepare_shutdown(error)
                    except BaseException as exc:
                        logging.getLogger(__name__).warning('Guidance cleanup capture failed (non-blocking): %s', exc)
                        error=error or f'{type(exc).__name__}: {exc}'
                        stop.set()
                        emit('guidance_cleanup_capture_failed',error=str(exc))
                robot.sft_home.block_policy()
                robot.disconnect()
            except BaseException as exc:
                error = error or f'{type(exc).__name__}: {exc}'
                stop.set()
                emit('owner_cleanup_failed', error=str(exc))
        emit('owner_closed', ok=error is None, error=error)
        reply(closed=True, ok=error is None, error=error)
        connection.close()
        if journal is not None:
            journal.close()
        for fd in locks:
            os.close(fd)


class DualArmSession:
    """Coordinate lifecycle and optional owner-thread runtime transactions.

    close() intentionally waits while an owner safely holds after failed home.
    SIGINT/TERM/HUP/QUIT request cleanup; they never terminate an owner process.
    Logs remain available while close waits. SIGKILL/power loss cannot be fixed
    by a Python cleanup contract.
    """
    required_roles=frozenset(('leader','follower'))

    def __init__(self, owners, *, project=PROJECT_ROOT, output_dir=None, timeout_s=180.):
        self.owners = tuple(owners)
        if (len(self.owners) != len(self.required_roles) or {s.role for s in self.owners} != self.required_roles
                or len({s.interface for s in self.owners}) != len(self.required_roles)
                or any(re.fullmatch(r'can[0-9]+', s.interface) is None for s in self.owners)):
            raise ValueError('Two distinct CAN interfaces, one leader and one follower, are required')
        self.project = Path(project)
        self.output_dir = Path(output_dir) if output_dir else runtime_runs_root(self.project)/'dual_b601'/str(time.time_ns())
        self.timeout_s = float(timeout_s)
        if not 0 < self.timeout_s <= 600:
            raise ValueError('Invalid lifecycle response deadline')
        self.context = mp.get_context('spawn')
        self.stop = self.context.Event()
        self.processes = {}
        self.connections = {}
        self.errors = {}
        self.finished = set()
        self.ready = False
        self.cancelled = False
        self.started = self.closed = False
        self.seq = 0
        self.lease = None
        self.previous_signals = {}
        self.watcher = None

    def _main_thread(self):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError('Dual-arm lifecycle must be coordinated from the main thread')

    @property
    def ready(self):
        return self._ready and not self.stop.is_set()

    @ready.setter
    def ready(self, value):
        self._ready = bool(value)

    def request_stop(self, *_):
        self.ready = False
        self.cancelled = True
        self.stop.set()

    def _collect(self, role):
        connection = self.connections[role]
        try:
            result = connection.recv()
        except (EOFError, OSError):
            return None
        if result.get('closed'):
            self.finished.add(role)
            if not result.get('ok'):
                self.errors[role] = result.get('error')
        return result

    def _watch_owners(self):
        # No robot access from this thread. A crashed peer cannot set stop.
        sentinels = [process.sentinel for process in self.processes.values()]
        while not self.stop.is_set():
            if wait(sentinels, timeout=.02):
                self.stop.set()
                return

    def _exchange(self, operation, payloads=None, *, timeout_s=None):
        self.ready = False
        if self.stop.is_set():
            raise PairStopped('Dual-arm stop already requested')
        self.seq += 1
        pending = set(self.connections)
        results = {}
        for role, connection in self.connections.items():
            connection.send(dict(operation=operation, seq=self.seq, payload=(payloads or {}).get(role, {})))
        deadline = time.monotonic()+(self.timeout_s if timeout_s is None else timeout_s)
        while pending:
            if self.stop.is_set():
                raise PairStopped('Dual-arm stop/fault; both owners are entering cleanup')
            if time.monotonic() >= deadline:
                raise PairStopped('Dual-arm response deadline expired; requesting cleanup')
            for connection in wait([self.connections[r] for r in pending], timeout=.02):
                role = next(r for r in pending if self.connections[r] is connection)
                result = self._collect(role)
                if not result or result.get('closed') or result.get('seq') != self.seq or not result.get('ok'):
                    raise PairStopped(f'{role}: owner lost or unexpected lifecycle response')
                results[role] = result.get('result')
                pending.remove(role)
        if self.stop.is_set():
            raise PairStopped('Stop requested before both arms became ready')
        self.ready = True
        return results

    def runtime_exchange(self, operation, payloads=None):
        self._main_thread()
        if not self.ready or self.closed or any(s.runtime_factory is None for s in self.owners):
            self.request_stop()
            raise PairStopped('Both runtime owners must be ready')
        if operation not in ('snapshot', 'prepare', 'commit','capture_hold','authorize_home'):
            self.request_stop()
            raise ValueError('Unknown runtime operation')
        try:
            return self._exchange('runtime:'+operation, payloads, timeout_s=.5)
        except BaseException:
            self.request_stop()
            raise

    def open(self):
        self._main_thread()
        if self.started or self.closed:
            raise RuntimeError('A dual-arm session may open only once')
        self.started = True
        try:
            self.output_dir.mkdir(parents=True, exist_ok=False)
            channels = sorted({spec.interface for spec in self.owners}) or ['can0']
            lease_stack = ExitStack()
            handles = []
            for ch in channels:
                handles.extend(lease_stack.enter_context(control_locks(self.project, channel=ch)))
            self.lease = lease_stack
            self.previous_signals = {sig: signal.signal(sig, self.request_stop) for sig in SIGNALS}
            for spec in self.owners:
                parent, child = self.context.Pipe()
                process = self.context.Process(target=_owner,
                    args=(spec, child, self.stop, tuple(_InheritedLock(fd) for fd in handles),
                          str(self.output_dir/(spec.role+'.jsonl'))), name='b601-'+spec.role)
                process.daemon = False
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.processes[spec.role] = process
                self.connections[spec.role] = parent
            self.watcher = threading.Thread(target=self._watch_owners, name='b601-owner-watch', daemon=True)
            self.watcher.start()
            self._exchange('connect')
            return self
        except BaseException:
            self.close()
            raise

    def reset(self):
        self._main_thread()
        if not self.ready or self.closed:
            raise PairStopped('Both arms must be ready before reset')
        try:
            self._exchange('reset')
        except BaseException:
            self.close()
            raise

    def close(self):
        self._main_thread()
        self.ready = False
        self.stop.set()
        if self.closed:
            if self.errors:
                raise PairStopped(str(self.errors))
            return
        with protect_cleanup():
            # Both owners see the shared stop BEFORE we wait for either one.
            remaining = set(self.processes)
            while remaining:
                for role in tuple(remaining):
                    connection = self.connections[role]
                    if connection.poll(.01):
                        self._collect(role)
                    process = self.processes[role]
                    process.join(timeout=.01)
                    if not process.is_alive():
                        if process.exitcode:
                            self.errors[role] = f'Owner exit code {process.exitcode}; hardware state unknown'
                        remaining.remove(role)
            for connection in self.connections.values():
                while connection.poll():
                    if self._collect(next(r for r,c in self.connections.items() if c is connection)) is None:
                        break
                connection.close()
            for role in self.processes.keys() - self.finished:
                self.errors[role] = 'Owner exited without cleanup confirmation; hardware state unknown'
            if self.watcher is not None:
                self.watcher.join()
            if self.lease is not None:
                self.lease.__exit__(None, None, None)
                self.lease = None
            self.closed = True
        for sig, handler in self.previous_signals.items():
            signal.signal(sig, handler)
        self.previous_signals.clear()
        if self.errors:
            raise PairStopped(str(self.errors))

    __enter__ = open

    def __exit__(self, *_):
        self.close()


def prehome_then_prepare(owners, prepare, **session_options):
    """Both arms must park successfully BEFORE loading a policy/model.

    The future runtime creates a NEW session afterward, so reconnect homes
    afresh. This preparation helper never retains an enabled parked robot.
    """
    with DualArmSession(owners, **session_options) as session:
        pass
    if session.cancelled:
        raise PairStopped('Preparation cancelled during homing/parking')
    return prepare()
