[← Back to Repository Root](../../README.md) · [RUA](../README.md) · [QUICKSTART](QUICKSTART.md)

# B601-RS × uni-robot-agent

> [!NOTE]
> **Status**: Available — sanitized patch, overlay, compat scripts, config templates & unit tests populated.  
> Upstream baseline: [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) (`96c72ba9dc6f840deac8ff5cba001c91f4100bd2`)

Robot-Use Agent (RUA) integration for the encoder-zeroed **Seeed ReBot B601-RS** (6-DoF arm + 1-DoF gripper, 7-D action) using a 3-process local isolation architecture on a single RTX 3090 (24 GB):

- **Process 1 (Environment Server)**: B601 Environment Server owning `can0` (`B601_CAN_LOCK_PATH`) and 3 sequential V4L2 USB cameras (`front`, `front_low`, `side` [wrist]).
- **Process 2 (Optional Standalone Actor)**: zero-dependency pure-PyTorch Wall-OSS-0.5 Actor backend (`uni_robot_agent.actor.v3`, zero `evo_rlt` / `lerobot` imports; used only in optional `hybrid` / `clean_hybrid` mode).
- **Process 3 (Agent CLI & Monitor)**: supports `direct`, `clean`, `readonly` (benchmarked **10/10** (*n*=10)), plus optional `hybrid` / `clean_hybrid` (15.3 s live integration smoke test; end-to-end hybrid task eval pending).

**Docs:** [uni-robot-agent Deep Dive](../../docs/rua_hybrid_agent.md)

## Real-Robot Demonstration

Direct `clean` mode (*"Unscrew the light bulb without letting it drop and place it inside the black rectangular box."*) — 19:26 run (59.1 s timelapse), 9-turn zero-fault completion with `verified_mode0` shutdown (**10/10**, *n*=10; paired profiling mean **19.2 min**):

<table width="100%">
  <tr>
    <td width="100%" align="center">
      <img src="../../assets/rua/rua_unscrew_bulb_to_box.gif" width="84%" alt="uni-robot-agent unscrew bulb and place into box">
      <br><sub><b>uni-robot-agent</b> · 19:26 run (59.1 s timelapse) · Direct <code>clean</code></sub>
    </td>
  </tr>
</table>

## Package Layout

```text
rua/B601_RS_over_uni-robot-agent/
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

Private provider adapters, internal relay URLs, host IPs, ports, and credentials are intentionally excluded. Connect any standard OpenAI- or DeepSeek-compatible endpoint via `UNI_ROBOT_AGENT_API_KEY` and `--provider-url`.

> [!WARNING]
> **Safety Redlines**: Always run `--probe` (read-only, no torque enable) before `--allow-motion --operator-authorized`. Keep physical workspace clear and e-stop accessible before starting the environment server.
