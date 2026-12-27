import fcntl
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from session_lock import protect_session_lock


class SessionLockTests(unittest.TestCase):
    def test_viewer_cannot_keep_lock_alive_after_episode_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "session.lock")
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
            child = None
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.set_inheritable(fd, True)
                with patch.dict(os.environ, {"B601_SESSION_LOCK_FD": str(fd)}):
                    protect_session_lock()
                    self.assertNotIn("B601_SESSION_LOCK_FD", os.environ)
                self.assertFalse(os.get_inheritable(fd))
                # Viewer remains alive and uses close_fds=False, reproducing Rerun.
                child = subprocess.Popen([sys.executable, "-c",
                    "import sys; print('ready', flush=True); sys.stdin.read()"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    text=True, close_fds=False)
                self.assertEqual(child.stdout.readline().strip(), "ready")
                with open(path, "a") as probe:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.close(fd)
                    fd = None
                    self.assertIsNone(child.poll())
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                if fd is not None: os.close(fd)
                if child is not None: child.communicate(timeout=5)

    def test_direct_episode_without_launcher(self):
        with patch.dict(os.environ, {}, clear=True):
            protect_session_lock()


if __name__ == "__main__": unittest.main()
