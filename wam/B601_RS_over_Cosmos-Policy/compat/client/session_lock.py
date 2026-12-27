"""Keep the launcher lock in the episode, never in viewer subprocesses."""
import os


def protect_session_lock():
    value = os.environ.pop("B601_SESSION_LOCK_FD", None)
    if value is not None:
        # The launcher intentionally passes this descriptor through exec once.
        # Keep it open here, but prevent any further exec from inheriting it.
        os.set_inheritable(int(value), False)
