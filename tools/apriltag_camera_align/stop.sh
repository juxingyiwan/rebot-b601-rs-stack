#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f data/server.pid ]]; then echo 'No server PID recorded'; exit 0; fi
pid=$(cat data/server.pid)
if [[ "$pid" =~ ^[0-9]+$ ]] && [[ -r /proc/$pid/cmdline ]] && tr '\0' ' ' </proc/"$pid"/cmdline | grep -Fq "$PWD/apriltag_align_live.py"; then
  kill -TERM "$pid"
  echo "Stopping camera server PID $pid"
  for _ in {1..30}; do
    if [[ ! -r /proc/$pid/cmdline ]] || ! tr '\0' ' ' </proc/"$pid"/cmdline | grep -Fq "$PWD/apriltag_align_live.py"; then exit 0; fi
    sleep .2
  done
  echo 'Camera server is still shutting down; check logs/server.log before restarting'
  exit 1
else
  echo 'Recorded process is no longer this camera server'
fi
