"""Main-thread hardware hosting and atomic outcome persistence for B601-RS."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import signal
import threading
import time
from typing import Any

from uni_robot_agent.services.hosting import HttpServer

from ..hardware.protocol import B601HardwareProtocol


def write_outcome(path: Path, hardware: B601HardwareProtocol, failure: BaseException | None) -> None:
    payload: dict[str, Any] = {
        "written_at_wall_s": time.time(),
        "fake": hardware.is_fake,
        "fault_reason": hardware.fault_reason,
        "fault_diagnostics": dict(getattr(hardware, "fault_diagnostics", {}) or {}),
        "failure": None if failure is None else f"{type(failure).__name__}: {failure}",
        "shutdown": None if hardware.shutdown_report is None else asdict(hardware.shutdown_report),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def serve_with_hardware_owner(
    app,
    hardware: B601HardwareProtocol,
    *,
    host: str = "localhost",
    port: int = 0,
    max_enabled_duration_s: float = 900.0,
) -> None:
    """Host FastAPI in a background thread so homing and SignalShield own the main thread."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("B601 hardware hosting must run on the Linux main thread")

    server = HttpServer(app, host, port)
    stopping = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_args: stopping.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    reason = "server_shutdown"
    try:
        server.start_background()
        while server._thread is not None and server._thread.is_alive() and not stopping.is_set():
            if hardware.shutdown_complete.is_set():
                break
            enabled_at = getattr(hardware, "enabled_at_monotonic", None)
            if (
                enabled_at is not None
                and not hardware.shutdown_requested.is_set()
                and time.monotonic() - enabled_at >= max_enabled_duration_s
            ):
                reason = "enabled_session_budget_exhausted"
                hardware.shutdown_requested.set()
            if hardware.shutdown_requested.wait(0.02):
                reason = hardware.fault_reason or (
                    reason if reason == "enabled_session_budget_exhausted" else "shutdown_requested"
                )
                hardware.safe_shutdown(reason)
                break
        if stopping.is_set():
            reason = "operator_signal"
    finally:
        server.request_stop()
        try:
            hardware.safe_shutdown(reason)
        finally:
            try:
                server.stop(timeout_s=10)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
