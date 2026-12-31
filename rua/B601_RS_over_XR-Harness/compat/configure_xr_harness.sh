#!/usr/bin/env bash
set -euo pipefail

# Provider-agnostic XR-Harness site configuration helper for B601-RS.
# Reads API credentials strictly from XR_BRAIN_API_KEY env var (never commits keys).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$PKG_ROOT/config.sh"

SAM3_URL="${XR_SAM3_URL}"
RAP_ADDR="${B601_RAP_BIND}"
MODEL_ID="${XR_BRAIN_MODEL}"
BASE_URL="${XR_BRAIN_BASE_URL}"
OUT_JSON="${XR_HARNESS_REPO}/var/site.b601.json"
SKIP_CHECK=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sam3-url) SAM3_URL="$2"; shift 2 ;;
    --rap-addr) RAP_ADDR="$2"; shift 2 ;;
    --model) MODEL_ID="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --skip-sam3-check) SKIP_CHECK=1; shift ;;
    -h|--help)
      cat <<'USAGE'
Usage: bash compat/configure_xr_harness.sh [options]
  --sam3-url <URL>     SAM3 HTTP endpoint (e.g. http://<SAM3_HOST>:<SAM3_PORT>)
  --rap-addr <ADDR>    B601 RAP v3 gRPC address (e.g. <HOST>:<PORT>, env: $B601_RAP_BIND)
  --model <MODEL_ID>   VLM model ID for XR-Harness Brain
  --base-url <URL>     OpenAI-compatible API base URL
  --out <PATH>         Output site JSON path (default: $XR_HARNESS_REPO/var/site.b601.json)
  --skip-sam3-check    Skip /health HTTP probe against SAM3 endpoint
Env:
  XR_BRAIN_API_KEY     API key passed via environment (never written to git)
USAGE
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "$SAM3_URL" && "$SKIP_CHECK" -eq 0 ]]; then
  "$PY_B601" - "$SAM3_URL" <<'PY'
import json, sys, urllib.request
url = sys.argv[1].rstrip("/") + "/health"
with urllib.request.urlopen(url, timeout=3.0) as resp:
    data = json.loads(resp.read().decode("utf-8"))
if data.get("ok") is not True:
    print(f"ERROR: SAM3 health check did not return ok=true: {data}", file=sys.stderr)
    sys.exit(1)
print(f"[ok] SAM3 healthy: {url}")
PY
fi

mkdir -p "$(dirname "$OUT_JSON")"
"$PY_B601" - "$OUT_JSON" "$SAM3_URL" "$RAP_ADDR" "$MODEL_ID" "$BASE_URL" <<'PY'
import json, sys
from pathlib import Path

out_path, sam3_url, rap_addr, model_id, base_url = sys.argv[1:6]
cfg = {
    "rap_address": rap_addr,
    "sam3_url": sam3_url or None,
    "brain": {
        "model": model_id or "<your-vlm-model>",
        "base_url": base_url or "https://api.example.com/v1",
        "api_key_env": "XR_BRAIN_API_KEY",
    },
}
Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(f"[ok] wrote sanitized site config template -> {out_path}")
PY
