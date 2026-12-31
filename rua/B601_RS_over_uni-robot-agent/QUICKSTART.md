[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × `uni-robot-agent` — QUICKSTART

> **Status**: Ready (patch, overlay, compat helpers, sanitized config templates & 5 test suites populated).  
> **Hardware prerequisites** (real-robot only): `lerobot_robot_seeed_b601` (`MIT`) + SocketCAN `1 Mbps` (`can0`) — see [`data/README.md`](../../data/README.md#0-hardware-driver-prerequisites).

## 1. Load Config & Clone Pinned Upstream

```bash
cd rua/B601_RS_over_uni-robot-agent
source ./config.sh
mkdir -p "$DEPS_DIR"

git clone "$RUA_UPSTREAM_URL" "$RUA_REPO"
git -C "$RUA_REPO" checkout "$RUA_UPSTREAM_COMMIT"
```

## 2. Apply Patch & Overlay

```bash
bash scripts/install_overlay.sh
bash scripts/install_overlay.sh --check
# Revert later if needed:
# bash scripts/install_overlay.sh --revert
```

## 3. Offline Checks (No Hardware Required)

```bash
bash compat/check_env.sh
bash compat/run_offline_tests.sh
```

## 4. Launch Template — Default Direct `clean` Mode

Export host/port variables explicitly in your shell (no host IPs or ports are hardcoded in this repository):

```bash
export RUA_HOST="<ENV_HOST>"
export RUA_ENV_PORT="<ENV_PORT>"
export RUA_MONITOR_PORT="<MONITOR_PORT>"
export UNI_ROBOT_AGENT_API_KEY="$OPENAI_API_KEY"

# Terminal 1: Read-only probe, then authorized environment server (requires on-site confirmation)
"$PY_B601" -m uni_robot_agent.integrations.rebot_b601.environment.server \
  --config "$ENV_CONFIG" --run-id probe_001 --probe
"$PY_B601" -m uni_robot_agent.integrations.rebot_b601.environment.server \
  --config "$ENV_CONFIG" --run-id run_001 --host "$RUA_HOST" --port "$RUA_ENV_PORT" \
  --allow-motion --operator-authorized

# Terminal 2: Agent CLI in Direct `clean` mode (benchmarked 10/10)
uni-robot-agent run \
  --integration rebot_b601 --robot-id follower1 \
  --env-url "http://${RUA_HOST}:${RUA_ENV_PORT}" \
  --model "<YOUR_VLM_MODEL>" --provider-url "https://api.example.com/v1" \
  --tool-profile clean \
  --monitor --monitor-host "$RUA_HOST" --monitor-port "$RUA_MONITOR_PORT"
```

## 5. Optional: Hybrid Mode with Standalone `Wall-OSS-0.5` Actor

> Only `15.3 s` live integration smoke test completed so far; end-to-end hybrid task evaluation is pending.

```bash
# Copy configs/rebot_b601_walloss05.example.toml -> actor.local.toml and replace
# host/checkpoint/sha256 AND set [http].port to an unquoted TOML integer.
HF_HUB_OFFLINE=1 "$PY_ACTOR" -m uni_robot_agent.services.actor.server --config "$ACTOR_CONFIG"

# Re-run Agent CLI with:
#   --tool-profile clean_hybrid --actor-config "$ACTOR_CONFIG"
```
