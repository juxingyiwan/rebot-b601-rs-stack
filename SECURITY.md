# Security & Physical Robot Safety Policy

This repository contains control code, calibration tools, and policy runners for physical **Seeed ReBot B601-RS** manipulators. Treat physical actuation safety with the same priority as software security.

## Physical Safety Redlines

1. **Offline first**: complete `python scripts/audit_repo.py`, shell syntax checks (`bash -n`), and hardware-free `pytest` suites before connecting CAN hardware or USB cameras.
2. **Explicit operator authorization**: never auto-enable motors or emit CAN control frames without explicit on-site approval, a clear workspace, and an immediately reachable emergency stop (e-stop). Per-package gates:
   - `uni-robot-agent` / `XR-Harness`: `--probe` (default read-only) vs. `--allow-motion --operator-authorized`.
   - `Cosmos Policy`: `--print-config` / `--preflight` (default read-only) vs. `--execute --operator-authorized`. *(Exception: interactive `compat/client/tools/initialize_robot.py` intentionally retains motor torque on normal Ctrl+C handoff so an attending operator can support the arm at the initialized pose before transferring control.)*
   - `Evo-RLT`: `configs/hardware/b601_execution_inhibit.json` (`inhibited: true` by default template) + `--execute` with verified identity and calibration checksums.
3. **Read-only probes before motion**: run `--probe` / `--print-config` checks before starting active control loops.
4. **Controlled shutdown**: allow homing and reverse-order motor disable (`verified_mode0`) to complete cleanly; never leave active Torque/MIT mode unmonitored. On off-zero homing failure or 115/125°C thermal events in `uni-robot-agent` / `XR-Harness`, motors intentionally hold position rather than dropping torque mid-air.

## Reporting Vulnerabilities or Safety Hazards

If you discover a **safety hazard** (unexpected torque enable, unguarded motion path, homing regression, thermal bypass) or a **security issue** (exposed credential, unsafe HTTP binding, command injection):

- **Do not** disclose exploit details or live unsafe reproduction commands in a public issue before a fix is ready.
- Open a private security advisory via GitHub **Security → Report a vulnerability** on [`juxingyiwan/rebot-b601-rs-stack`](https://github.com/juxingyiwan/rebot-b601-rs-stack/security/advisories).
- Include the affected package path, commit SHA, minimal offline reproduction steps (no hardware required if possible), and expected safe behavior.

## Scope

This policy covers original code in `overlay/`, `compat/`, `tools/`, `scripts/`, and `configs/`. Upstream vulnerabilities should also be reported to the respective upstream projects listed in [NOTICE.md](NOTICE.md).
