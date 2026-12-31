#!/usr/bin/env bash
set -euo pipefail

# Read-only import & sanitized config check (never touches CAN/USB hardware).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

export PYTHONPATH="$XR_HARNESS_REPO/adapters${PYTHONPATH:+:$PYTHONPATH}"
"$PY_B601" - "$PKG_ROOT/configs/station.example.json" <<'PY'
import sys
from pathlib import Path

import rap.runtime
import rebot_b601_rap
import xr_b601_platform_patch
from rebot_b601_rap.hw.config import load_station_config

cfg = load_station_config(Path(sys.argv[1]))
print(f"[ok] imports: rap.runtime, rebot_b601_rap, xr_b601_platform_patch")
print(f"[ok] example config valid: can={cfg.can_channel}@{cfg.can_bitrate}, cameras={list(cfg.cameras.specs())}")
PY
