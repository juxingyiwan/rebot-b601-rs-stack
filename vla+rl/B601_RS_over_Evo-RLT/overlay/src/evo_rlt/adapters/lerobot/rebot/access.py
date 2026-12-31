"""Hardware access preconditions; no CAN imports or I/O."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[5]


def runtime_runs_root(project=PROJECT_ROOT):
    override = os.environ.get('EVO_RLT_DEBUG_LOG_DIR', '').strip()
    if override:
        return Path(override).expanduser().resolve() / 'runtime'
    return Path(project) / 'runs'


def resolve_can_lock_path(channel='can0', *, project=PROJECT_ROOT):
    env_lock = os.environ.get('B601_CAN_LOCK_PATH', '').strip()
    if env_lock:
        base = Path(env_lock).expanduser()
        if base.is_dir():
            return base / f'rebot-b601-{channel}.lock'
        if channel != 'can0':
            return base.with_name(f'{base.stem}-{channel}{base.suffix}')
        return base
    if Path(project).resolve() != PROJECT_ROOT.resolve():
        local = Path(project) / 'runs/locks'
        local.mkdir(parents=True, exist_ok=True)
        return local / f'rebot-b601-{channel}.lock'
    return Path(tempfile.gettempdir()) / f'rebot-b601-{channel}.lock'


def execution_status():
    marker = PROJECT_ROOT/'configs/hardware/b601_execution_inhibit.json'
    if not marker.is_file():
        raise RuntimeError('Missing B601 execution status; refuse to open hardware')
    status = json.loads(marker.read_text(encoding='utf-8'))
    if type(status.get('inhibited')) is not bool:
        raise RuntimeError('Invalid B601 execution status')
    return status


def require_hardware_available(operation='runtime'):
    if operation not in ('runtime', 'read_only', 'home', 'position_probe', 'compensation_probe', 'supported_teleop', 'handoff_probe', 'recording_trial', 'policy_trial'):
        raise ValueError('Unknown hardware operation')
    status = execution_status()
    if operation == 'read_only':
        return  # Query-only code cannot enable a motor.
    if operation == 'policy_trial':
        if status.get('native_position_probe_allowed') is True and status.get('native_home_maintenance_allowed') is True:
            return
        raise RuntimeError('Single-follower policy trial requires native position and home permissions')
    if operation == 'recording_trial':
        if (status.get('native_position_probe_allowed') is True
                and status.get('native_compensation_probe_allowed') is True):
            return
        raise RuntimeError('Recording trial requires position and compensation commissioning permissions')
    if operation == 'handoff_probe':
        if (status.get('native_position_probe_allowed') is True
                and status.get('native_compensation_probe_allowed') is True):
            return
        raise RuntimeError('Handoff probe requires both position and compensation commissioning permissions')
    if operation == 'home' and status.get('native_home_maintenance_allowed') is True:
        return
    if operation == 'position_probe' and status.get('native_position_probe_allowed') is True:
        return
    if operation == 'compensation_probe' and status.get('native_compensation_probe_allowed') is True:
        return
    if operation == 'supported_teleop' and status.get('externally_supported_teleop_allowed') is True:
        return
    if status.get('inhibited') is not False:
        raise RuntimeError('B601 hardware execution is inhibited: '+str(status.get('reason', 'inspection required')))


@contextmanager
def control_locks(project=PROJECT_ROOT, channel='can0'):
    import fcntl
    lock_path = resolve_can_lock_path(channel, project=project)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    paths = [lock_path]
    with ExitStack() as stack:
        handles = []
        for path in paths:
            lock = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f'B601 is owned by another session: {path}') from exc
            handles.append(lock.fileno())
        yield tuple(handles)
