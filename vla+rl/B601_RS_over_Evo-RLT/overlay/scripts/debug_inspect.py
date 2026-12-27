#!/usr/bin/env python3
'''Inspect isolated Evo-RLT debug logs under debug_logs/ (separate from runs/).'''
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
ERROR_PATTERN = re.compile(
    r"(Traceback \(most recent call last\)|RuntimeError:|CommandRejected|IdentityMismatchError|"
    r"ThermalReturnRequired|home_failed|fault_holding|emergency_release|\bERROR\b|\bFATAL\b|\[DEBUG FAIL\])"
)


def debug_root() -> Path:
    override = os.environ.get("EVO_RLT_DEBUG_ROOT", "").strip()
    return Path(override).expanduser().resolve() if override else (REPO_ROOT / "debug_logs")


def resolve_target(root: Path, target: str) -> Path:
    if not root.exists():
        raise FileNotFoundError(f"Debug root does not exist yet: {root}")
    if target == "latest":
        p = root / "latest"
        if p.exists():
            return p.resolve()
        dirs = sorted([d for d in root.iterdir() if d.is_dir() and d.name != "steps"])
        if not dirs:
            raise FileNotFoundError(f"No debug runs found under {root}")
        return dirs[-1]
    for cand in (root / "steps" / target, root / target):
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(f"Debug target '{target}' not found under {root}")


def list_runs(root: Path) -> int:
    if not root.exists():
        print(f"No debug_logs directory at {root}")
        return 0
    runs = sorted(
        [d for d in root.iterdir() if d.is_dir() and d.name != "steps"],
        key=lambda p: p.name,
        reverse=True,
    )
    if not runs:
        print(f"No debug runs recorded under {root}")
        return 0
    print(f"{'STATUS':<8} {'CODE':<5} {'DUR(s)':<8} {'STEP':<28} {'HOST':<18} {'RUN_DIR'}")
    print("-" * 100)
    for d in runs:
        sum_p = d / "summary.json"
        meta_p = d / "meta.json"
        summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        status = summary.get("status", "RUNNING")
        code = str(summary.get("exit_code", "-"))
        dur = str(summary.get("duration_s", "-"))
        step = meta.get("step") or summary.get("step") or d.name
        host = meta.get("host", "-")
        print(f"{status:<8} {code:<5} {dur:<8} {step:<28} {host:<18} {d.name}")
    return 0


def inspect_run(log_dir: Path, tail_n: int) -> int:
    meta_p = log_dir / "meta.json"
    sum_p = log_dir / "summary.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}

    print(f"=== DEBUG LOG INSPECTION: {log_dir} ===")
    print(f"Step:       {meta.get('step') or summary.get('step', log_dir.name)}")
    print(f"Status:     {summary.get('status', 'UNKNOWN')} (exit={summary.get('exit_code', '?')}, duration={summary.get('duration_s', '?')}s)")
    print(f"Host/User:  {meta.get('user', '?')}@{meta.get('host', '?')} | Conda: {meta.get('conda_prefix', '')}")
    print(f"Started:    {meta.get('started_at', '?')} -> Finished: {summary.get('finished_at', '?')}")
    print(f"Command:    {meta.get('command', '?')}")

    for sub in ("runtime", "smoke_outputs"):
        sub_dir = log_dir / sub
        if not sub_dir.exists():
            continue
        files = sorted(p for p in sub_dir.rglob("*") if p.is_file())
        if files:
            print(f"\n--- Generated under {sub}/ ({len(files)} files) ---")
            for f in files[:40]:
                print(f"  {f.relative_to(log_dir)} ({f.stat().st_size} B)")
            if len(files) > 40:
                print(f"  ... and {len(files) - 40} more files")

    error_hits: list[str] = []
    console_p = log_dir / "console.log"
    console_lines: list[str] = []
    if console_p.exists():
        console_lines = console_p.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, line in enumerate(console_lines, 1):
            if ERROR_PATTERN.search(line):
                error_hits.append(f"console.log:{idx}: {line}")

    runtime_dir = log_dir / "runtime"
    if runtime_dir.exists():
        for ev_p in sorted(runtime_dir.rglob("events.jsonl")):
            for idx, line in enumerate(ev_p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if ERROR_PATTERN.search(line):
                    error_hits.append(f"{ev_p.relative_to(log_dir)}:{idx}: {line}")

    if error_hits:
        print(f"\n--- Error / Fault Highlights ({len(error_hits)} matches, showing up to 30) ---")
        for hit in error_hits[:30]:
            print(" ", hit)
    else:
        print("\n--- Error / Fault Highlights: none ---")

    if console_lines:
        tail = console_lines[-tail_n:] if tail_n > 0 else []
        print(f"\n--- console.log tail ({len(tail)}/{len(console_lines)} lines) ---")
        for line in tail:
            print(line)
    else:
        print("\n--- console.log: empty or missing ---")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="latest", help="Step name, run dir name, or 'latest'")
    parser.add_argument("--list", action="store_true", help="List all recorded debug runs")
    parser.add_argument("--tail", type=int, default=25, help="Lines of console.log tail to show")
    args = parser.parse_args(argv)

    root = debug_root()
    if args.list:
        return list_runs(root)
    log_dir = resolve_target(root, args.target)
    return inspect_run(log_dir, tail_n=args.tail)


if __name__ == "__main__":
    raise SystemExit(main())
