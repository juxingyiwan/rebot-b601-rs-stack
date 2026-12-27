import json
import os
from pathlib import Path
import subprocess
import sys

from evo_rlt.adapters.lerobot.rebot import access
from evo_rlt.adapters.lerobot.rebot.events import Journal

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_runtime_runs_root_isolation_and_journal(tmp_path, monkeypatch):
    monkeypatch.delenv('EVO_RLT_DEBUG_LOG_DIR', raising=False)
    assert access.runtime_runs_root(tmp_path) == tmp_path / 'runs'

    dbg_dir = tmp_path / 'debug_logs' / 'run_1'
    monkeypatch.setenv('EVO_RLT_DEBUG_LOG_DIR', str(dbg_dir))
    assert access.runtime_runs_root(tmp_path) == dbg_dir.resolve() / 'runtime'

    runs_before = (tmp_path / 'runs').exists()
    j = Journal.create()
    try:
        j('smoke_event', ok=True)
    finally:
        j.close()

    assert (tmp_path / 'runs').exists() == runs_before
    events = list((dbg_dir / 'runtime' / 'b601_lifecycle').glob('*/events.jsonl'))
    assert len(events) == 1
    assert '"smoke_event"' in events[0].read_text(encoding='utf-8')


def test_debug_step_wrapper_and_inspector(tmp_path):
    dbg_root = tmp_path / 'debug_logs'
    env = dict(os.environ, EVO_RLT_DEBUG_ROOT=str(dbg_root))

    ok = subprocess.run(
        ['bash', str(REPO_ROOT / 'scripts/debug_step.sh'), 'unit_pass', '--',
         sys.executable, '-c', 'import os; print("DBG:", os.environ["EVO_RLT_DEBUG_LOG_DIR"])'],
        env=env, text=True, capture_output=True, check=False,
    )
    assert ok.returncode == 0
    step_dir = (dbg_root / 'steps' / 'unit_pass').resolve()
    summary = json.loads((step_dir / 'summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'PASS' and summary['exit_code'] == 0
    assert (step_dir / 'meta.json').is_file()
    assert 'DBG:' in (step_dir / 'console.log').read_text(encoding='utf-8')
    assert (dbg_root / 'latest').resolve() == step_dir

    fail = subprocess.run(
        ['bash', str(REPO_ROOT / 'scripts/debug_step.sh'), 'unit_fail'],
        input='echo "failing step"\nexit 7\n',
        env=env, text=True, capture_output=True, check=False,
    )
    assert fail.returncode == 7
    fail_sum = json.loads((dbg_root / 'steps' / 'unit_fail' / 'summary.json').read_text(encoding='utf-8'))
    assert fail_sum['status'] == 'FAIL' and fail_sum['exit_code'] == 7

    insp = subprocess.run(
        [sys.executable, str(REPO_ROOT / 'scripts/debug_inspect.py'), 'unit_pass'],
        env=env, text=True, capture_output=True, check=True,
    )
    assert 'Status:     PASS' in insp.stdout

    lst = subprocess.run(
        [sys.executable, str(REPO_ROOT / 'scripts/debug_inspect.py'), '--list'],
        env=env, text=True, capture_output=True, check=True,
    )
    assert 'unit_pass' in lst.stdout and 'unit_fail' in lst.stdout


def test_conda_cxx_pth_enables_torchcodec_ffmpeg7():
    import site
    from pathlib import Path
    import torchcodec._core.ops as ops

    assert any((Path(sp) / '_evo_rlt_conda_cxx.pth').is_file() for sp in site.getsitepackages())
    major, lib_path = ops.load_torchcodec_shared_libraries()
    assert major == 7, f"expected FFmpeg 7 TorchCodec backend, got {major} ({lib_path})"
