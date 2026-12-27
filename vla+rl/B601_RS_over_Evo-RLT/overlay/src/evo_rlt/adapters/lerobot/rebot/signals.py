"""Ordinary termination requests never bypass motor-owner cleanup."""
from contextlib import contextmanager
import signal
import threading

SIGNALS = tuple(getattr(signal, n) for n in ('SIGINT','SIGTERM','SIGHUP','SIGQUIT') if hasattr(signal,n))


@contextmanager
def protect_cleanup():
    previous = {}
    pending = []
    def defer(signum, frame):
        if not pending:
            pending.append((signum, frame))
    if threading.current_thread() is threading.main_thread():
        previous = {sig: signal.signal(sig, defer) for sig in SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if pending:
            sig, frame = pending[0]
            handler = previous.get(sig)
            if callable(handler):
                handler(sig, frame)


class ShutdownSignals:
    def __init__(self):
        self.shutdown_event = threading.Event()
        self.previous = {sig: signal.signal(sig, self.request) for sig in SIGNALS}

    def request(self, *_):
        self.shutdown_event.set()

    def close(self):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


@contextmanager
def stop_signals():
    def stop(signum, _):
        raise KeyboardInterrupt(f'B601 stop requested by signal {signum}')
    previous = {sig: signal.signal(sig, stop) for sig in SIGNALS}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

