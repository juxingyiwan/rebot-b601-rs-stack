from __future__ import annotations

import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path
from setuptools import build_meta as _orig
from setuptools.build_meta import *  # noqa: F401,F403

_PTH_NAME = "_evo_rlt_conda_cxx.pth"
_PTH_CONTENT = (
    "import ctypes, os, sys; "
    "_p = os.path.join(sys.prefix, 'lib', 'libstdc++.so.6'); "
    "sys.platform == 'linux' and os.path.isfile(_p) and ctypes.CDLL(_p, mode=ctypes.RTLD_GLOBAL)\n"
).encode("utf-8")


def _inject_pth(wheel_dir: str, wheel_name: str) -> str:
    """Inject a startup .pth preload hook into built/editable wheels so Conda libstdc++ precedes PyPI torch."""
    wheel_path = Path(wheel_dir) / wheel_name
    digest = base64.urlsafe_b64encode(hashlib.sha256(_PTH_CONTENT).digest()).rstrip(b"=").decode("ascii")
    size_str = str(len(_PTH_CONTENT))

    with zipfile.ZipFile(wheel_path, "r") as zin:
        entries = [(info, zin.read(info.filename)) for info in zin.infolist()]

    record_name = next(info.filename for info, _ in entries if info.filename.endswith(".dist-info/RECORD"))
    tmp_path = wheel_path.with_suffix(".whl.tmp")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr(_PTH_NAME, _PTH_CONTENT)
        for info, data in entries:
            if info.filename == _PTH_NAME:
                continue
            if info.filename == record_name:
                buf = io.StringIO(data.decode("utf-8"))
                rows = [r for r in csv.reader(buf) if r and r[0] != _PTH_NAME]
                rows.insert(0, [_PTH_NAME, f"sha256={digest}", size_str])
                out_buf = io.StringIO()
                csv.writer(out_buf, lineterminator="\n").writerows(rows)
                zout.writestr(info, out_buf.getvalue().encode("utf-8"))
            else:
                zout.writestr(info, data)
    tmp_path.replace(wheel_path)
    return wheel_name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build a wheel with the Conda libstdc++ startup hook included."""
    name = _orig.build_wheel(wheel_directory, config_settings, metadata_directory)
    return _inject_pth(wheel_directory, name)


def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    """Build an editable wheel with the Conda libstdc++ startup hook included."""
    name = _orig.build_editable(wheel_directory, config_settings, metadata_directory)
    return _inject_pth(wheel_directory, name)
