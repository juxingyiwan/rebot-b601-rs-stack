#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ROOT="$PWD"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then PYTHON_BIN="python3"; fi
CAMERA_DEVICE="${CAMERA_DEVICE:-0}"
HOST="${HOST:-127.0.0.1}"
print_web_urls() {
  "$PYTHON_BIN" - "$pid" <<'PY'
import ipaddress
from pathlib import Path
import subprocess
import sys

args = Path('/proc', sys.argv[1], 'cmdline').read_bytes().decode().split('\0')
def option(name, default):
    value = default
    for i, arg in enumerate(args):
        if arg == name and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith(name + '='):
            value = arg.split('=', 1)[1]
    return value

host, port = option('--host', '127.0.0.1'), option('--port', '8080')
if host == '0.0.0.0':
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
    print(f'On the experiment machine: http://127.0.0.1:{port}')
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
nohup "$PYTHON_BIN" -u "$ROOT/apriltag_align_live.py" --camera "$CAMERA_DEVICE" --host "$HOST" --start-paused --dual-image-reference "$@" >logs/server.log 2>&1 </dev/null 9>&- &
pid=$!
echo "$pid" > data/server.pid
sleep 2
if ! kill -0 "$pid" 2>/dev/null; then cat logs/server.log; exit 1; fi
echo "Started PID $pid (camera paused). Open a web address below and click Enable Camera when needed."
print_web_urls
