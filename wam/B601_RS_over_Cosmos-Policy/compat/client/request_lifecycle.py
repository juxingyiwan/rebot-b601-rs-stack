"""Bound a single HTTP exchange; late workers never deliver a policy result."""
import queue
import threading
import time

REQUEST_TIMEOUT_SECONDS = 15.0
CONNECT_TIMEOUT_SECONDS = 3.0


class QueryCancelled(RuntimeError):
    """The operator invalidated the pending request."""


def bounded_call(call, *, timeout_s=None, cancel_event=None):
    """Use an absolute deadline, including slow/trickled response bodies.

    The daemon owns only network work. On timeout/cancel its eventual result is
    discarded; it cannot call the controller or command hardware. Socket-level
    timeouts and the caller's finally block still release connection resources.
    """
    timeout_s = REQUEST_TIMEOUT_SECONDS if timeout_s is None else timeout_s
    if timeout_s <= 0:
        raise ValueError('Request timeout must be positive')
    result = queue.Queue(maxsize=1)
    abandoned = threading.Event()
    deadline = time.monotonic() + timeout_s

    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise QueryCancelled('Operator stopped the pending request')

    def exchange():
        try:
            value = (True, call(), time.monotonic())
        except Exception as exc:
            value = (False, exc, time.monotonic())
        if not abandoned.is_set():
            result.put_nowait(value)

    check_cancelled()
    threading.Thread(target=exchange, name='b601-http-exchange', daemon=True).start()
    try:
        while True:
            check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'Policy request exceeded {timeout_s:g}s; pending action discarded')
            try:
                ok, value, completed_at = result.get(timeout=min(.05, remaining))
            except queue.Empty:
                continue
            check_cancelled()
            if completed_at > deadline or time.monotonic() > deadline:
                raise TimeoutError(f'Policy request exceeded {timeout_s:g}s; pending action discarded')
            if not ok:
                raise value
            return value
    finally:
        abandoned.set()
