# Contributing

Contributions that improve reproducibility, real-robot safety, documentation clarity, or hardware-free test coverage for **Seeed ReBot B601-RS** are welcome.

## Repository Contract

Follow [REPO_SPEC.md](REPO_SPEC.md) for all structural and licensing rules:

- **Upstream isolation**: never commit upstream forks directly. Clone pinned upstream commits into `<package>/native/` (gitignored), store minimal upstream diffs in `patches/*.patch` with a per-file table in `patches/PATCH_MANIFEST.md`, and put new code in `overlay/` or `compat/`.
- **Naming**: place adaptation packages under the appropriate paradigm bucket (`vla+rl/`, `rua/`, `wam/`, `vla/`, `tools/`) using `B601_RS_over_<Target>/`.
- **Single config entry**: centralize environment overrides in `config.sh` using `${VAR:-default}` syntax.
- **Executable scripts & LF line endings**: `.gitattributes` enforces LF across text files; mark all new `.sh` scripts executable (`git update-index --chmod=+x path/to/script.sh`). Shell launchers target Linux (`readlink -f`, `/proc/<pid>`).
- **Sanitized templates only**: commit `*.example.json` / `*.example.toml` placeholders; never commit weights, datasets, `.mp4` videos, `.whl` files, logs, host paths, private IPs, motor UIDs, USB serials, or credentials.

## Mandatory Pre-PR Checks

Run all checks locally before opening a pull request. GitHub Actions (`.github/workflows/ci.yml`) runs **6 jobs**:

1. **Repo Audit & Shell Syntax** (`audit-and-shell`): `python scripts/audit_repo.py` + `bash -n` on all `.sh` scripts.
2. **AprilTag Alignment Tests** (`apriltag-unit-tests`): synthetic/mock `pytest` suite + CLI `--help` smoke checks.
3. **Cosmos B601 Pure-Python Tests** (`cosmos-pure-python-tests`): pinned upstream patch/overlay check, `serve.py --help`, `run_episode_native.sh --print-config`, and driver-free `pytest` suites.
4. **Evo-RLT B601 Pure-Python Tests** (`evo-rlt-pure-python-tests`): pinned upstream patch/overlay check, `rebot_plan` CLI import check, and hardware-free guardrail/storage tests.
5. **uni-robot-agent B601 Integration Tests** (`uni-robot-agent-b601-tests`): pinned upstream patch/overlay check, `check_env.sh`, kinematics/safety/integration/hybrid + standalone `walloss05` Actor tests.
6. **XR-Harness B601 Integration Tests** (`xr-harness-b601-tests`): pinned upstream overlay check, `check_env.sh`, `rebot_b601_rap --help`, and full offline gRPC/adapter suite.

```bash
# 1. Spec, sanitization, LF/mode, link/anchor, syntax, undefined-name & size audit
python scripts/audit_repo.py

# 2. Shell syntax check across all scripts
find . -path ./.git -prune -o -name '*.sh' -print0 | xargs -0 bash -n

# 3. Hardware-free unit tests (AprilTag alignment tool)
(cd tools/apriltag_camera_align && python -m pytest -q)
```

For real-robot safety changes, also run the affected package's offline test suite (`bash compat/run_offline_tests.sh`) and describe any hardware verification performed (with clear operator safety confirmation).

## Licensing

By submitting a contribution, you agree that your original changes are licensed under **Apache-2.0** ([LICENSE](LICENSE)), and that changes inside `patches/*.patch` remain compatible with the respective upstream baseline license documented in [NOTICE.md](NOTICE.md).
