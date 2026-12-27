[← Package README](README.md) · [Repository Root](../../README.md)

# B601-RS × `uni-robot-agent` — QUICKSTART

> **Status**: Ready (patch, overlay, compat helpers, sanitized config templates & 5 test suites populated).  
> **Hardware prerequisites** (real-robot only): `lerobot_robot_seeed_b601` (`MIT`) + SocketCAN `1 Mbps` (`can0`) — see [`data/README.md`](../../data/README.md#0-hardware-driver-prerequisites).

## 1. Load Config & Clone Pinned Upstream

```bash
cd agentic_robot/B601_RS_over_RUA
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

## 4. Three-Process Launch Template

```bash
# Terminal 1: Read-only probe, then authorized environment server (requires on-site confirmation)
"$PY_B601" -m uni_robot_agent.integrations.rebot_b601.environment.server \
  --config "$ENV_CONFIG" --run-id probe_001 --probe
"$PY_B601" -m uni_robot_agent.integrations.rebot_b601.environment.server \
  --config "$ENV_CONFIG" --run-id run_001 --host 127.0.0.1 --port "$RUA_ENV_PORT" \
  --allow-motion --operator-authorized

# Terminal 2: Standalone Wall-OSS-0.5 Actor server (hybrid mode)
HF_HUB_OFFLINE=1 "$PY_ACTOR" -m uni_robot_agent.services.actor.server --config "$ACTOR_CONFIG"

# Terminal 3: Agent CLI (replace endpoint/model/key with your own OpenAI/DeepSeek-compatible API)
export UNI_ROBOT_AGENT_API_KEY="$OPENAI_API_KEY"
uni-robot-agent run \
  --integration rebot_b601 --robot-id follower1 \
  --env-url "http://127.0.0.1:${RUA_ENV_PORT}" \
  --model "<your-vlm-model>" --provider-url "https://api.example.com/v1" \
  --tool-profile clean_hybrid --actor-config "$ACTOR_CONFIG" \
  --monitor --monitor-host 127.0.0.1 --monitor-port "$RUA_MONITOR_PORT"
```
