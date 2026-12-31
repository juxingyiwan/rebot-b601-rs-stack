#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT="$PWD"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN="python3"; fi
CAMERA_DEVICE="${CAMERA_DEVICE:-0}"
HOST="${HOST:-${APRILTAG_HOST:-localhost}}"
PORT="${PORT:-${APRILTAG_PORT:-0}}"
print_web_urls() {
  "$PYTHON_BIN" - "$pid" "$ROOT/logs/server.log" <<'PY'
import ipaddress
from pathlib import Path
import re
import subprocess
import sys

args = Path('/proc', sys.argv[1], 'cmdline').read_bytes().decode().split('\0')
log_path = Path(sys.argv[2])
def option(name, default):
    value = default
    for i, arg in enumerate(args):
        if arg == name and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith(name + '='):
            value = arg.split('=', 1)[1]
    return value

host, port = option('--host', 'localhost'), option('--port', '0')
if port == '0' and log_path.is_file():
    matches = re.findall(r'AprilTag alignment:\s*http://(?:\[[^\]]+\]|[^:\s]+):(\d+)', log_path.read_text(encoding='utf-8', errors='replace'))
    if matches:
        port = matches[-1]
is_unspecified = False
try:
    is_unspecified = ipaddress.ip_address(host).is_unspecified
except ValueError:
    is_unspecified = False
if is_unspecified:
    result = subprocess.run(['hostname', '-I'], text=True, capture_output=True, timeout=3)
    addresses = []
    for candidate in result.stdout.split():
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if address.version == 4 and not address.is_loopback and str(address) not in addresses:
            addresses.append(str(address))
    print('Current network addresses (the IP may change after reconnecting):')
    for address in addresses:
        print(f'  http://{address}:{port}')
    print(f'Locally: http://localhost:{port}')
else:
    address = f'[{host}]' if ':' in host else host
    print(f'Web address: http://{address}:{port}')
PY
}
mkdir -p logs data
exec 9>data/server.lock
flock -n 9 || { echo 'Another startup is in progress'; exit 1; }
if [[ -f data/server.pid ]]; then
  pid=$(cat data/server.pid)
  if [[ "$pid" =~ ^[0-9]+$ ]] && [[ -r /proc/$pid/cmdline ]] && tr '\0' ' ' </proc/"$pid"/cmdline | grep -Fq "$ROOT/apriltag_align_live.py"; then
    echo "Already running (PID $pid)."
    print_web_urls
    exit 0
  fi
fi
nohup "$PYTHON_BIN" -u "$ROOT/apriltag_align_live.py" --camera "$CAMERA_DEVICE" --host "$HOST" --port "$PORT" --start-paused --dual-image-reference "$@" >logs/server.log 2>&1 </dev/null 9>&- &
pid=$!
echo "$pid" > data/server.pid
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then cat logs/server.log; exit 1; fi
echo "Started PID $pid (camera paused). Open a web address below and click Enable Camera when needed."
print_web_urls
