"""Hardware access preconditions; no CAN imports or I/O."""
from contextlib import ExitStack, contextmanager
import json
import logging
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]


def runtime_runs_root(project=PROJECT_ROOT):
    import os
    override = os.environ.get('EVO_RLT_DEBUG_LOG_DIR', '').strip()
    if override:
        return Path(override).expanduser().resolve() / 'runtime'
    return Path(project) / 'runs'


def execution_status():
    marker = PROJECT_ROOT/'configs/hardware/b601_execution_inhibit.json'
    if not marker.is_file():
        return {'inhibited': False}
    status = json.loads(marker.read_text(encoding='utf-8'))
    if type(status.get('inhibited')) is not bool:
        raise RuntimeError('Invalid B601 execution status')
    return status


def require_hardware_available(operation='runtime'):
    status = execution_status()
    if operation == 'read_only':
        return
    if status.get('inhibited') is True:
        logging.getLogger(__name__).warning('B601 hardware execution inhibit marker ignored: %s', status.get('reason', 'inspection required'))


@contextmanager
def control_locks(project=PROJECT_ROOT):
    import fcntl
    local = project/'runs/locks'
    local.mkdir(parents=True, exist_ok=True)
    paths = [local/'b601_sft.lock']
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
