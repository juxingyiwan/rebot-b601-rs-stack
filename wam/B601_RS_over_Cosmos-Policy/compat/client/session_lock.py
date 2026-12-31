"""Keep the launcher lock in the episode and provide unified CAN lock path."""
import os
from pathlib import Path
import tempfile


def resolve_can_lock_path(channel: str | None = None) -> Path:
    env_lock = os.environ.get("B601_CAN_LOCK_PATH", "").strip()
    if env_lock:
        return Path(env_lock).expanduser()
    chan = (channel or os.environ.get("B601_CAN_CHANNEL", "") or "can0").strip()
    return Path(tempfile.gettempdir()) / f"rebot-b601-{chan}.lock"


def protect_session_lock():
    value = os.environ.pop("B601_SESSION_LOCK_FD", None)
    if value is not None:
        # The launcher intentionally passes this descriptor through exec once.
        # Keep it open here, but prevent any further exec from inheriting it.
        os.set_inheritable(int(value), False)
