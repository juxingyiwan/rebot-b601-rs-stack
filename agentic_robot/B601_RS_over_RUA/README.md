[← Back to Repository Root](../../README.md) · [Agentic Robot](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × `uni-robot-agent`

> **Status**: `Available` (sanitized patch, overlay, compat scripts, config templates & unit tests populated)  
> Upstream baseline: [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) (`main` @ `96c72ba9dc6f840deac8ff5cba001c91f4100bd2`)

Hybrid embodied VLM planner + local VLA actor integration for **Seeed ReBot B601-RS** using a **3-process local isolation architecture** on a single RTX 3090 (24 GB):

- **Process 1 (`:18830`)**: B601 Environment Server owning `can0` and 3 sequential V4L2 USB cameras.
- **Process 2 (`:18834`)**: Standalone zero-dependency PyTorch **`Wall-OSS-0.5`** Actor backend (`uni_robot_agent.actor.v3`, zero `evo_rlt` / `lerobot` imports).
- **Process 3 (`:8765`)**: Agent CLI & Web Monitor supporting `direct`, `clean`, `readonly`, `hybrid`, and `clean_hybrid`.

Technical report: [uni-robot-agent Hybrid Agent Deep Dive](../../docs/rua_hybrid_agent.md)

## Real-Robot Demonstrations

Direct `clean` mode (`"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."`) — zero-fault completion with `verified_mode0` shutdown:

| Standard Indoor Lighting (`60.2 s` highlight) | Daylight / Sunlight & Shadows (`57.8 s` highlight) |
| :---: | :---: |
| ![uni-robot-agent indoor unscrew and place](../../assets/rua/rua_unscrew_bulb_to_box_indoor.gif) | ![uni-robot-agent daylight unscrew and place](../../assets/rua/rua_unscrew_bulb_to_box_daylight.gif) |

## Package Layout

```text
agentic_robot/B601_RS_over_RUA/
├── README.md                  # Package overview & 3-process architecture
├── QUICKSTART.md              # Sequential command checklist
├── config.sh                  # Single environment variable entry (${VAR:-default})
├── patches/
│   ├── PATCH_MANIFEST.md      # Per-file diff manifest (6 upstream files, +35/-10)
│   └── uni_robot_agent_96c72ba.patch
├── overlay/
│   └── uni_robot_agent/
│       ├── integrations/rebot_b601/           # 17 Python modules (kinematics, safety, driver, server)
│       └── services/actor/backends/walloss05/ # 5 Python modules (zero-dep PyTorch Actor backend)
├── compat/
│   ├── check_env.sh           # Read-only import & actor registry check
│   └── run_offline_tests.sh   # Hardware-free pytest runner (B601 + Wall-OSS-0.5 Actor)
├── configs/
│   ├── rebot_b601_direct.example.json         # Sanitized env server config template
│   └── rebot_b601_walloss05.example.toml      # Sanitized standalone Actor config template
├── scripts/
│   └── install_overlay.sh     # Idempotent apply / --check / --revert installer
└── tests/                     # 5 unit test suites (integration, kinematics, safety, hybrid, actor)
```

## Provider Policy

Private provider adapters, internal relay URLs, and credentials are intentionally excluded. Connect any standard OpenAI- or DeepSeek-compatible endpoint via `UNI_ROBOT_AGENT_API_KEY` and `--provider-url`.

## Safety Redlines

- Always run `--probe` (read-only, no torque enable) before `--allow-motion --operator-authorized`.
- Keep physical workspace clear and e-stop accessible before starting the environment server.
