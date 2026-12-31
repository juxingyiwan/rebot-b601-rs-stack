"""Standalone HTTP environment server CLI for ReBot B601-RS."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

from uni_robot_agent.artifacts.store import ArtifactStore
from uni_robot_agent.services.environment.contracts import EpisodeInfo
from uni_robot_agent.services.environment.routes import build_router
from uni_robot_agent.services.environment.service import EnvironmentService
from uni_robot_agent.services.hosting import create_app

from ..config import load_station_config
from .adapter import RebotB601Adapter
from .hosting import serve_with_hardware_owner, write_outcome


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to StationConfig JSON")
    parser.add_argument("--run-id", required=True, help="Unique run identifier")
    parser.add_argument("--output-root", default="runs", help="Directory containing run outputs")
    parser.add_argument("--host", default=os.environ.get("RUA_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("RUA_ENV_PORT") or "0"))
    parser.add_argument("--fake", action="store_true", help="Use deterministic in-memory FakeB601Hardware")
    parser.add_argument("--probe", action="store_true", help="Read state & capture once, then exit")
    parser.add_argument("--allow-motion", action="store_true", help="Enable motors and startup homing")
    parser.add_argument(
        "--operator-authorized",
        action="store_true",
        help="Explicit per-run operator authorization required for real motion",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    if args.allow_motion and args.probe:
        raise SystemExit("--allow-motion and --probe are mutually exclusive")
    if args.allow_motion and not args.fake and not args.operator_authorized:
        raise SystemExit("Real hardware motion requires --operator-authorized")

    cfg = load_station_config(args.config)
    out = Path(args.output_root) / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "station-config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    if args.fake:
        from ..hardware.fake import FakeB601Hardware

        hardware = FakeB601Hardware(cfg)
    else:
        from ..hardware.driver import RealB601Hardware

        hardware = RealB601Hardware(cfg)

    failure: BaseException | None = None
    artifacts = ArtifactStore(out / "environment")
    service: EnvironmentService | None = None
    try:
        hardware.open_observation()
        if args.allow_motion:
            hardware.enable()
        adapter = RebotB601Adapter(hardware, cfg, episode_id=args.run_id, motion=args.allow_motion)
        info = EpisodeInfo(
            episode_id=args.run_id,
            integration="rebot_b601",
            task=cfg.task,
            environment=adapter.description,
            capabilities=["published_observations"] + (["native", "deferred_step_observation"] if args.allow_motion else []),
            metadata={
                "task_id": cfg.task_id,
                "robot_id": cfg.robot_id,
                "physical_hardware": not args.fake,
                "fake": args.fake,
                "motion_enabled": args.allow_motion,
            },
        )
        service = EnvironmentService(adapter, info, artifacts)
        snapshot = service.initialize()
        (out / "environment-info.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")
        (out / "initial-observation.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

        if args.probe:
            hw_snap = hardware.read_state()
            report = {
                "run_id": args.run_id,
                "robot_id": cfg.robot_id,
                "fake": args.fake,
                "motion_enabled": args.allow_motion,
                "camera_names": list(snapshot["cameras"]),
                "state": snapshot["state"],
                "hardware_diagnostics": {
                    "physical_motor_deg": [round(float(v), 3) for v in hw_snap.physical_deg],
                    "temperature_max_c": round(float(hw_snap.temperature_max_c), 1),
                    "motor_temperature_c": dict(hw_snap.motor_temperature_c),
                    "motor_torque_nm": dict(hw_snap.motor_torque_nm),
                    "modes": dict(hw_snap.modes),
                    "startup_latched_faults": dict(getattr(hardware, "preflight_latched_faults", {})),
                },
                "motor_enable_or_motion_sent": args.allow_motion,
            }
            (out / "probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2))
            return 0

        app = create_app(build_router(service))
        serve_with_hardware_owner(
            app,
            hardware,
            host=args.host,
            port=args.port,
            max_enabled_duration_s=cfg.motion.max_enabled_duration_s,
        )
        return 0
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            if service is not None:
                service.close()
            else:
                hardware.close()
        finally:
            artifacts.close()
            try:
                write_outcome(out / "environment-outcome.json", hardware, failure)
            except Exception as exc:
                print(f"Failed to persist environment outcome: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
