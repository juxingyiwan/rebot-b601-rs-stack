# Security & Physical Robot Safety Policy

This repository contains control code, calibration tools, and policy runners for physical **Seeed ReBot B601-RS** manipulators. Treat physical actuation safety with the same priority as software security.

## Physical Safety Redlines

1. **Offline first**: complete `python scripts/audit_repo.py`, shell syntax checks (`bash -n`), and hardware-free `pytest` suites before connecting CAN hardware or USB cameras.
2. **Explicit operator authorization**: never auto-enable motors or emit CAN control frames without explicit on-site approval (`--allow-motion --operator-authorized` / manual confirmation), a clear workspace, and an immediately reachable emergency stop (e-stop).
3. **Read-only probes before motion**: run `--probe` / `--print-config` checks before starting active control loops.
4. **Controlled shutdown**: allow homing and reverse-order motor disable (`verified_mode0`) to complete cleanly; never leave active Torque/MIT mode unmonitored.

## Reporting Vulnerabilities or Safety Hazards

If you discover a **safety hazard** (unexpected torque enable, unguarded motion path, homing regression, thermal bypass) or a **security issue** (exposed credential, unsafe HTTP binding, command injection):

- **Do not** disclose exploit details or live unsafe reproduction commands in a public issue before a fix is ready.
- Open a private security advisory via GitHub **Security → Report a vulnerability** on [`juxingyiwan/rebot-b601-rs-stack`](https://github.com/juxingyiwan/rebot-b601-rs-stack/security/advisories).
- Include the affected package path, commit SHA, minimal offline reproduction steps (no hardware required if possible), and expected safe behavior.

## Scope

This policy covers original code in `overlay/`, `compat/`, `tools/`, `scripts/`, and `configs/`. Upstream vulnerabilities should also be reported to the respective upstream projects listed in [NOTICE.md](NOTICE.md).
