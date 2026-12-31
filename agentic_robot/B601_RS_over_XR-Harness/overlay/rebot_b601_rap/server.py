"""Self-contained single-process RAP v3 gRPC server for ReBot B601-RS.

Drives ReBot B601-RS directly in-process via B601LocalBackend (zero external project
code dependency) and serves RAP v3 gRPC via rap.runtime.Runtime + rap.server.start_server().
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import sys

from rap.runtime import Runtime
from rap.server import start_server

from .adapter import RebotB601Adapter
from .backend import B601LocalBackend

def resolve_default_config() -> str:
    env_cfg = os.environ.get("B601_CONFIG") or os.environ.get("XR_B601_CONFIG")
    if env_cfg:
        return env_cfg
    return str(Path(__file__).resolve().parents[1] / "configs" / "station.example.json")


def build_runtime(
    *,
    config_path: str | None = None,
    fake: bool = False,
    allow_motion: bool = False,
    operator_authorized: bool = False,
    runtime_id: str | None = None,
) -> tuple[Runtime, RebotB601Adapter]:
    resolved_config = config_path or resolve_default_config()
    if not fake and not Path(resolved_config).expanduser().is_file():
        raise FileNotFoundError(
            f"Station config not found: {resolved_config}. "
            "Pass --config <path> or set B601_CONFIG."
        )
    backend = B601LocalBackend.from_config_path(
        resolved_config,
        fake=fake,
        allow_motion=allow_motion,
        operator_authorized=operator_authorized,
    )
    adapter = RebotB601Adapter(backend, allow_motion=allow_motion)
    runtime = Runtime(
        adapter.capabilities,
        adapter,
        adapter,
        devices=adapter.devices,
        runtime_id=runtime_id or f"b601-{socket.gethostname()}",
        env=adapter,
        read_only=False,  # Write gate enforced fail-closed in RebotB601Adapter & B601LocalBackend
        read_timeout_s=35.0,
    )
    return runtime, adapter


async def serve(args: argparse.Namespace) -> None:
    if args.fake and not Path(args.config).expanduser().is_file():
        raise FileNotFoundError(
            f"Station config not found: {args.config}. "
            "Pass --config configs/station.example.json or set B601_CONFIG."
        )
    runtime, adapter = build_runtime(
        config_path=args.config,
        fake=args.fake,
        allow_motion=args.allow_motion,
        operator_authorized=args.operator_authorized,
        runtime_id=args.runtime_id,
    )
    server, port = await start_server(runtime, bind=args.bind)
    mode = "ALLOW_MOTION" if args.allow_motion else "READ_ONLY (--probe)"
    hw = "fake" if args.fake else "real"
    print(
        f"ReBot B601-RS RAP v3 ready on {args.bind} (port={port}) | "
        f"mode={mode} | hardware={hw} | config={args.config} | "
        f"cameras={list(adapter.camera_names)}",
        flush=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    try:
        await stop_event.wait()
    finally:
        print("Shutting down ReBot B601-RS RAP v3 (homing + mode=0 disable)...", flush=True)
        await server.stop(grace=2.0)
        report = adapter.transport.close("signal_shutdown")
        if report is not None:
            print("B601 shutdown report:", json.dumps(report, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Standalone RAP v3 gRPC server for ReBot B601-RS")
    parser.add_argument("--config", default=resolve_default_config())
    parser.add_argument("--bind", default=os.environ.get("B601_RAP_BIND", "127.0.0.1:50056"))
    parser.add_argument("--runtime-id", default=os.environ.get("B601_RAP_RUNTIME_ID"))
    parser.add_argument("--fake", action="store_true", help="Run with pure-memory FakeHardware (no CAN/USB)")
    parser.add_argument("--operator-authorized", action="store_true", help="Confirm operator presence for physical motion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true", help="Read-only mode (no motor power or motion)")
    mode.add_argument("--allow-motion", action="store_true", help="Enable motion control (requires --operator-authorized on real hardware)")
    args = parser.parse_args(argv)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
