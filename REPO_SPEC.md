[← Back to Repository Root](README.md) · [中文首页](README.zh-CN.md)

# Repository Specification (`REPO_SPEC.md`)

Unified layout, packaging, safety, and hygiene contract for the **ReBot B601-RS Embodied AI Stack**. Inspired by the `patch + overlay + config.sh` isolation model of `Rebot-B601-RS-Tutorial`, tightened with automated checks in [`scripts/audit_repo.py`](scripts/audit_repo.py).

## 1. Top-Level Paradigm Buckets (No Spaces in Paths)

| Directory | Purpose |
| --- | --- |
| `vla+rl/` | Real-robot offline-to-online RL post-training packages (e.g., `B601_RS_over_Evo-RLT/`) |
| `rua/` | Robot-Use Agent (RUA) packages (e.g., `B601_RS_over_uni-robot-agent/`, `B601_RS_over_XR-Harness/`) |
| `wam/` | World Action Model packages (e.g., `B601_RS_over_Cosmos-Policy/`, `B601_RS_over_FastWAM/`) |
| `vla/` | VLA fine-tuning & alignment packages (e.g., `B601_RS_over_Wall-OSS-0.5/`) |
| `tools/` | Standalone hardware, calibration, and reproducibility utilities (e.g., `apriltag_camera_align/`) |
| `data/` | Shared ReBot B601-RS hardware contract, camera/CAN specs, and LeRobot v3.0 schema |
| `docs/` | Cross-track architecture specs, technical deep-dives, and hardware/safety references |
| `assets/` | Curated GIFs, CAD schematics, and training/telemetry PNGs (`<= 10 MB` per file) |
| `scripts/` | Repository-level governance and automated checks (`audit_repo.py`) |

## 2. Naming & Package Tiers

Algorithm adaptation packages use `B601_RS_over_<Target>/`. Every directory falls into one of three tiers:

| Tier | Required Files / Directories | Example |
| --- | --- | --- |
| **Full Reproduction Package** | `README.md`, `QUICKSTART.md`, `config.sh`, `patches/PATCH_MANIFEST.md`, `overlay/`, `compat/`, `configs/`, `scripts/install_overlay.sh`, `tests/` | `vla+rl/B601_RS_over_Evo-RLT/`, `rua/B601_RS_over_uni-robot-agent/`, `rua/B601_RS_over_XR-Harness/`, `wam/B601_RS_over_Cosmos-Policy/` |
| **Lightweight Entry Package** | `README.md`, `QUICKSTART.md` (links directly to standalone public repo & video showcase; avoids duplicating maintained source trees) | `wam/B601_RS_over_FastWAM/`, `vla/B601_RS_over_Wall-OSS-0.5/` |
| **Standalone Tool Package** | `README.md`, `QUICKSTART.md`, `tests/` | `tools/apriltag_camera_align/` |

## 3. Upstream Isolation & Patching Rules

1. **Never edit upstream repos in place**: clone pinned upstream commits into `<package>/native/` (gitignored).
2. **All upstream deltas live in** `patches/`: maintain `<upstream>.patch` and a per-file table in `patches/PATCH_MANIFEST.md`.
3. **New code lives in** `overlay/` and `compat/`: `scripts/install_overlay.sh` must support default apply, `--check`, and `--revert`.
4. **Single config entry**: every Full Reproduction Package centralizes environment variables in `config.sh` using `${VAR:-default}` syntax with zero hardcoded user paths or host addresses.
5. **Sanitized templates only**: commit `*.example.json` / `*.example.toml` in `configs/`; exclude model weights, datasets, `.whl`, `.mp4`, logs, and runtime dumps.

## 4. Language Policy

- Root entry points maintain **bilingual parity**: `README.md` (English) and `README.zh-CN.md` (Chinese).
- Sub-packages maintain **one authoritative technical** `README.md` plus a command-only `QUICKSTART.md` to avoid drift across duplicate translations.

## 5. Real-Robot Safety Redlines

1. **Offline first**: complete syntax/config checks, unit tests, and offline replay before connecting physical hardware.
2. **No unauthorized actuation**: scripts and automation must never enable motors or send CAN control frames without explicit on-site operator authorization (`--allow-motion --operator-authorized` / manual confirmation), clear workspace, and ready e-stop.

## 6. Automated Audit Gate

Run before every commit:

```bash
python scripts/audit_repo.py
```

Enforces: structural contract compliance (this spec), zero references to deprecated layouts, zero sensitive strings/private IPs/internal relays/private repos/literal temp paths, zero broken relative Markdown links/images, valid Python syntax and conservative AST undefined-name checks across all `.py` files, and `<= 10 MB` file size limit.

## 7. Licensing & Attribution Policy

- **Original code, tools, scripts, configs & docs** (`overlay/`, `compat/`, `tools/`, `scripts/`, `configs/`, `docs/`): licensed under **Apache-2.0** ([LICENSE](LICENSE)).
- **Upstream patches** (`patches/*.patch`): remain compatible with each respective upstream baseline (`Apache-2.0` or `MIT`).
- **External hardware specs & pretrained weights**: hardware references (`Seeed-Projects/reBot-DevArm`, `CERN-OHL-W-2.0`) are cited strictly as external interfaces; pretrained model weights and datasets are not redistributed and follow their original licenses.
- **Per-baseline table**: keep exact upstream commits, license identifiers, and attribution boundaries synchronized in [NOTICE.md](NOTICE.md).

## 8. Open-Source Release Quality Standard

Every release candidate on `main` must satisfy these enforceable standards:

- **Cross-platform line endings & script permissions**: `.gitattributes` enforces `eol=lf` for `.sh`, `.patch`, `.py`, `.md`, `.json`, `.toml`, `.yml`, `.yaml`, `.ini`, `.txt`, `.html`, and `.svg`; every tracked `.sh` script carries executable Git mode `100755`.
- **Automated CI verification**: `.github/workflows/ci.yml` runs `scripts/audit_repo.py`, `bash -n` on all `.sh` files, and hardware-free `pytest` suites on every push and pull request.
- **Explicit hardware prerequisites**: external driver dependencies (`lerobot_robot_seeed_b601`, `motorbridge`, `python-can`, SocketCAN `1 Mbps`) are documented in [data/README.md](data/README.md) and linked from every real-robot `QUICKSTART.md`.
- **Community & safety governance**: root includes [SECURITY.md](SECURITY.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CITATION.cff](CITATION.cff), and structured issue forms under `.github/ISSUE_TEMPLATE/`.
- **All-green offline suites & zero leakage**: offline test entry points exit `0` with `0` failures and zero host-specific artifacts (hardware camera serials, tooling env prefixes, personal dataset namespaces, private IPs, or credentials).
