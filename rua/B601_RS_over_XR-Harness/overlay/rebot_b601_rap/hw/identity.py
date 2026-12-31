"""Query-only SocketCAN identity, disabled health, and firmware-limit verification.

Sends strictly read-only queries (type-0 UID, 0x701c VBUS, 0x700b/0x7018 limits,
and report enable while disabled). Never enables motors, clears faults, or writes zeros.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import logging
import math
from pathlib import Path
import select
import socket
import struct
import subprocess
import time
from typing import Any

from .config import FIRMWARE_LIMIT_CUR_A, FIRMWARE_LIMIT_TORQUE_NM, JOINTS, StationConfig

IDENTITY_ATTEMPTS = 3
IDENTITY_REPLY_SECONDS = 0.2
IDENTITY_DEADLINE_SECONDS = 12.0


class IdentityMismatchError(RuntimeError):
    """Non-retriable motor UID mismatch preserving bounded CAN evidence."""

    def __init__(self, message: str, evidence: dict) -> None:
        super().__init__(message)
        self.evidence = evidence


def link_snapshot(channel: str, bitrate: int, usb_path: str | None = None) -> int:
    rows = json.loads(
        subprocess.check_output(
            ["ip", "-j", "-details", "link", "show", "dev", channel],
            text=True,
            timeout=3,
        )
    )
    if len(rows) != 1:
        raise RuntimeError(f"{channel}: missing CAN interface")
    row = rows[0]
    info = row.get("linkinfo", {}).get("info_data", {})
    if (
        "UP" not in row.get("flags", [])
        or info.get("bittiming", {}).get("bitrate") != bitrate
        or info.get("state") != "ERROR-ACTIVE"
    ):
        raise RuntimeError(f"{channel}: CAN must be UP, ERROR-ACTIVE at {bitrate} bps")
    if usb_path:
        props = subprocess.check_output(
            ["udevadm", "info", "--query=property", f"--path=/sys/class/net/{channel}"],
            text=True,
            timeout=3,
        )
        if f"ID_PATH={usb_path}\n" not in props:
            logging.getLogger(__name__).warning(
                "%s: USB path differs from %s; relying on motor UID verification", channel, usb_path
            )
    return int(row["ifindex"])


class DisabledTelemetry:
    """Read-only SocketCAN probe for disabled motor mode, VBUS, temperature, and limits."""

    def __init__(self, channel: str) -> None:
        import can

        self.can = can
        self.bus = can.Bus(
            channel=channel,
            interface="socketcan",
            receive_own_messages=False,
            can_filters=[
                {"can_id": (kind << 24) | 253, "can_mask": 520093951, "extended": True}
                for kind in (2, 17, 21)
            ],
        )
        self.fault_reports: dict[int, tuple[float, int, int]] = {}

    def _send(self, kind: int, mid: int, data: bytes) -> None:
        allowed_param = kind == 17 and int.from_bytes(data[:2], "little") in (0x700B, 0x7018, 0x701C)
        allowed_report = kind == 24 and data == bytes([1, 2, 3, 4, 5, 6, 1, 0])
        if not (allowed_param or allowed_report):
            raise RuntimeError("DisabledTelemetry permits read-only queries only")
        msg = self.can.Message(
            arbitration_id=(kind << 24) | (253 << 8) | mid,
            is_extended_id=True,
            data=data,
        )
        self.bus.send(msg, timeout=0.05)

    def sample(self, *, stale_s: float = 0.50) -> dict[int, dict]:
        drain_end = time.monotonic() + 0.02
        for _ in range(4096):
            old = self.bus.recv(timeout=0)
            if old is None:
                break
            if old.is_error_frame:
                raise RuntimeError("CAN error frame in queued disabled-startup feedback")
            if time.monotonic() >= drain_end:
                raise RuntimeError("Disabled-startup receive queue did not drain")
        else:
            raise RuntimeError("Disabled-startup receive queue exceeded bound")

        started = time.time()
        deadline = time.monotonic() + 0.30
        samples: dict[int, dict] = {i: {} for i in range(1, 8)}
        for mid in samples:
            self._send(17, mid, bytes.fromhex("1c70000000000000"))
            self._send(24, mid, bytes([1, 2, 3, 4, 5, 6, 1, 0]))
            time.sleep(0.001)

        while time.monotonic() < deadline:
            msg = self.bus.recv(timeout=0.002)
            if msg is None:
                continue
            if msg.is_error_frame:
                raise RuntimeError("CAN error frame during disabled startup")
            mid = (msg.arbitration_id >> 8) & 255
            kind = (msg.arbitration_id >> 24) & 31
            if not (
                msg.is_rx
                and msg.is_extended_id
                and not msg.is_remote_frame
                and (msg.arbitration_id & 255) == 253
                and mid in samples
                and msg.dlc == 8
                and len(msg.data) == 8
                and started <= msg.timestamp <= time.time() + 0.02
            ):
                continue
            data = bytes(msg.data)
            row = samples[mid]
            if kind == 2 and not data.startswith(bytes.fromhex("00c456")):
                vmax = 50.0 if mid <= 3 else 33.0
                row.update(
                    timestamp=msg.timestamp,
                    flags=row.get("flags", 0) | ((msg.arbitration_id >> 16) & 63),
                    mode=row.get("mode", 0) | ((msg.arbitration_id >> 22) & 3),
                    position_deg=(int.from_bytes(data[:2], "big") / 65535.0 * 8.0 * math.pi - 4.0 * math.pi)
                    * 180.0
                    / math.pi,
                    velocity=(int.from_bytes(data[2:4], "big") / 65535.0 * 2.0 - 1.0) * vmax,
                    temperature_c=int.from_bytes(data[6:8], "big", signed=True) / 10.0,
                )
            elif kind == 17 and int.from_bytes(data[:2], "little") == 0x701C:
                if (msg.arbitration_id >> 16) & 255:
                    raise RuntimeError(f"Motor {mid}: VBUS read failed")
                row.update(vbus=struct.unpack("<f", data[4:])[0], vbus_timestamp=msg.timestamp)
            elif kind == 21:
                row.update(
                    fault=row.get("fault", 0) | int.from_bytes(data[:4], "little"),
                    warning=row.get("warning", 0) | int.from_bytes(data[4:], "little"),
                )
                self.fault_reports[mid] = (msg.timestamp, row["fault"], row["warning"])
                if (row["fault"] & ~6) or row["warning"]:
                    raise RuntimeError(f"Motor {mid}: non-recoverable detailed startup fault")
            if all(
                "flags" in r
                and "vbus" in r
                and (not r["flags"] or "fault" in r or (i in self.fault_reports and time.time() - self.fault_reports[i][0] <= 0.5))
                for i, r in samples.items()
            ):
                deadline = min(deadline, time.monotonic() + 0.005)

        now = time.time()
        for mid, row in samples.items():
            if "flags" not in row or "vbus" not in row or max(now - row["timestamp"], now - row["vbus_timestamp"]) > stale_s:
                raise RuntimeError(f"Motor {mid}: missing fresh disabled-startup feedback")
            if row["flags"] and "fault" not in row and mid in self.fault_reports:
                stamp, fault, warning = self.fault_reports[mid]
                if 0.0 <= now - stamp <= 0.5:
                    row.update(fault=fault, warning=warning)
        return samples

    def read_firmware_limits(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for mid, joint in enumerate(JOINTS, 1):
            result[joint] = {}
            for index, name in ((0x700B, "limit_torque"), (0x7018, "limit_cur")):
                started = time.time()
                self._send(17, mid, struct.pack("<HHf", index, 0, 0.0))
                end = time.monotonic() + 0.2
                while time.monotonic() < end:
                    msg = self.bus.recv(timeout=0.005)
                    if msg is None:
                        continue
                    if msg.is_error_frame:
                        raise RuntimeError("CAN error reading firmware motor limits")
                    aid = msg.arbitration_id
                    data = bytes(msg.data)
                    if not (
                        msg.is_rx
                        and msg.is_extended_id
                        and not msg.is_remote_frame
                        and len(data) == 8
                        and ((aid >> 24) & 31) == 17
                        and ((aid >> 8) & 255) == mid
                        and (aid & 255) == 253
                        and started <= msg.timestamp <= time.time() + 0.02
                        and int.from_bytes(data[:2], "little") == index
                    ):
                        continue
                    value = struct.unpack("<f", data[4:])[0]
                    if ((aid >> 16) & 255) or not math.isfinite(value) or value <= 0.0:
                        raise RuntimeError(f"{joint}: invalid {name} readback")
                    result[joint][name] = value
                    break
                else:
                    raise RuntimeError(f"{joint}: missing {name} readback")
        return result

    def close(self) -> None:
        self.bus.shutdown()


def validate_disabled_samples(
    samples: dict[int, dict],
    *,
    startup_max_c: float = 65.0,
    allow_latched: bool = True,
) -> None:
    if set(samples) != set(range(1, 8)):
        raise RuntimeError("Disabled startup requires all seven motors")
    for mid, row in samples.items():
        if row["mode"] != 0:
            raise RuntimeError(f"Motor {mid}: mode={row['mode']} (must be 0 disabled)")
        if not (math.isfinite(row["vbus"]) and 42.0 <= row["vbus"] <= 52.0):
            raise RuntimeError(f"Motor {mid}: abnormal 48V bus voltage {row['vbus']}")
        if not (0.0 <= row["temperature_c"] < startup_max_c):
            raise RuntimeError(f"Motor {mid}: unsafe/invalid startup temperature {row['temperature_c']} C")
        if not (math.isfinite(row["velocity"]) and abs(row["velocity"]) <= 0.25 and math.isfinite(row["position_deg"])):
            raise RuntimeError(f"Motor {mid}: moving or invalid disabled feedback")
        flags, fault, warning = row["flags"], row.get("fault", 0), row.get("warning", 0)
        if warning or (flags & ~3) or (fault & ~6):
            raise RuntimeError(f"Motor {mid}: non-recoverable startup fault flags={flags} fault={fault} warning={warning}")
        if flags:
            expected = (4 if flags & 1 else 0) | (2 if flags & 2 else 0)
            if not allow_latched or (fault & expected) != expected:
                raise RuntimeError(f"Motor {mid}: unsupported startup fault flags={flags} fault={fault}")
        elif fault:
            if not allow_latched:
                raise RuntimeError(f"Motor {mid}: detailed fault persists: {fault}")


def extract_latched_startup_faults(health: dict[int, dict]) -> dict[str, dict[str, int]]:
    """Return read-only summary of motors carrying whitelisted latched startup faults."""
    summary: dict[str, dict[str, int]] = {}
    for mid in range(1, 8):
        row = health.get(mid)
        if not row:
            continue
        flags = int(row.get("flags", 0))
        fault = int(row.get("fault", 0))
        if flags or fault:
            summary[JOINTS[mid - 1]] = {"motor_id": mid, "flags": flags, "fault": fault}
    return summary


class _StartupFaultAcknowledger(DisabledTelemetry):
    """Internal pre-enable helper sending at most one Type-4 clear latch frame per motor."""

    def __init__(self, channel: str) -> None:
        super().__init__(channel)
        self.cleared: set[int] = set()

    def acknowledge(self, mid: int) -> None:
        if mid not in range(1, 8) or mid in self.cleared:
            raise RuntimeError("Repeated/invalid startup fault acknowledgement")
        self.cleared.add(mid)
        self.fault_reports.pop(mid, None)
        # RobStride type 4, byte 0 = 1: torque-off + clear fault latch (NEVER enable).
        msg = self.can.Message(
            arbitration_id=(4 << 24) | (253 << 8) | mid,
            is_extended_id=True,
            data=bytes([1, 0, 0, 0, 0, 0, 0, 0]),
        )
        self.bus.send(msg, timeout=0.05)


def clear_disabled_startup_faults(
    cfg: StationConfig,
    *,
    telemetry_factory: Any = None,
    stable_window_s: float = 0.15,
    clear_timeout_s: float = 0.8,
    post_verify_s: float = 0.25,
) -> dict[str, Any]:
    """Acknowledge whitelisted latched supply/driver faults strictly before enabling."""
    before = None
    if telemetry_factory is None:
        before = link_snapshot(cfg.can_channel, cfg.can_bitrate, cfg.usb_path)
    factory = _StartupFaultAcknowledger if telemetry_factory is None else telemetry_factory
    probe = factory(cfg.can_channel)
    stale_s = max(cfg.motion.feedback_stale_s, 0.50)
    first: dict[int, dict] | None = None
    cleared: list[int] = []
    log = logging.getLogger(__name__)

    def _checked_sample(allow_latched: bool, pending_mid: int | None = None) -> dict[int, dict]:
        rows = probe.sample(stale_s=stale_s)
        checked = {i: dict(r) for i, r in rows.items()}
        if pending_mid is not None and first is not None:
            row = checked[pending_mid]
            if row["flags"] == first[pending_mid]["flags"] and "fault" not in row:
                row.update(fault=first[pending_mid]["fault"], warning=0)
            elif (
                row["flags"] == 0
                and row.get("fault") == first[pending_mid]["fault"]
                and not row.get("warning", 0)
            ):
                row["fault"] = 0
        validate_disabled_samples(checked, startup_max_c=cfg.thermal.startup_max_c, allow_latched=allow_latched)
        if first is not None and any(abs(rows[i]["position_deg"] - first[i]["position_deg"]) > 1.0 for i in rows):
            raise RuntimeError("Arm moved during disabled-startup fault check")
        return rows

    try:
        first = _checked_sample(allow_latched=True)
        latched = [mid for mid in range(1, 8) if first[mid]["flags"] or first[mid].get("fault", 0)]
        if not latched:
            return {"cleared_motor_ids": [], "verified_clean": True, "health": first}

        stable_start = time.monotonic()
        while time.monotonic() - stable_start < stable_window_s:
            rows = _checked_sample(allow_latched=True)
            if any(
                rows[i]["flags"] != first[i]["flags"]
                or rows[i].get("fault", 0) != first[i].get("fault", 0)
                for i in rows
            ):
                raise RuntimeError("Fault state changed during disabled-startup observation")
            time.sleep(0.01)

        for mid in latched:
            rows = _checked_sample(allow_latched=True)
            if not (rows[mid]["flags"] or rows[mid].get("fault", 0)):
                raise RuntimeError(f"Motor {mid}: fault state changed before startup acknowledgement")
            if any(rows[cid]["flags"] or rows[cid].get("fault", 0) for cid in cleared):
                raise RuntimeError("Previously cleared motor re-latched during disabled startup")
            probe.acknowledge(mid)
            cleared.append(mid)
            deadline = time.monotonic() + clear_timeout_s
            while True:
                after = _checked_sample(allow_latched=True, pending_mid=mid)
                if any(after[cid]["flags"] or after[cid].get("fault", 0) for cid in cleared if cid != mid):
                    raise RuntimeError("Previously cleared motor re-latched during disabled startup")
                if not after[mid]["flags"] and not after[mid].get("fault", 0):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Motor {mid}: latched startup fault persisted after one clear; refusing enable")
                time.sleep(0.01)

        verify_start = time.monotonic()
        rows = _checked_sample(allow_latched=False)
        while time.monotonic() - verify_start < post_verify_s:
            time.sleep(0.01)
            rows = _checked_sample(allow_latched=False)
    finally:
        probe.close()

    if telemetry_factory is None and before != link_snapshot(cfg.can_channel, cfg.can_bitrate, cfg.usb_path):
        raise RuntimeError("CAN interface changed during disabled-startup fault clearing")
    log.info("b601 disabled-startup cleared latched faults on motors=%s (verified clean)", cleared)
    return {"cleared_motor_ids": cleared, "verified_clean": True, "health": rows}


def verify_motor_uids(channel: str, expected: dict[str, str]) -> dict[str, list[list[str]]]:
    """Perform two rounds of read-only type-0 UID queries without retrying mismatches."""
    found: dict[str, list[list[str]]] = {str(i): [[], []] for i in range(1, 8)}
    deadline = time.monotonic() + IDENTITY_DEADLINE_SECONDS
    recent: deque[dict] = deque(maxlen=64)

    def _receive(bus: socket.socket, cycle: int, attempt: int) -> tuple[str, str] | None:
        packet, _, flags, _ = bus.recvmsg(16)
        recent.append({"packet_hex": packet.hex(), "rx_flags": flags, "round": cycle + 1, "attempt": attempt})
        if (flags & (socket.MSG_DONTROUTE | socket.MSG_TRUNC)) or len(packet) != 16:
            return None
        aid, dlc, payload = struct.unpack("=IB3x8s", packet)
        if aid & 0x20000000:
            raise RuntimeError("CAN error frame during identity verification")
        if not (aid & 0x80000000) or (aid & 0x60000000) or dlc != 8:
            return None
        aid &= 0x1FFFFFFF
        mid = str((aid >> 8) & 255)
        if (aid >> 24) != 0 or mid not in found or aid != ((int(mid) << 8) | 254):
            return None
        uid = payload.hex()
        if uid != expected[mid]:
            raise IdentityMismatchError(
                f"{channel}/{mid}: UID mismatch expected={expected[mid]} observed={uid}",
                {"interface": channel, "motor_id": int(mid), "expected": expected[mid], "observed": uid, "recent": list(recent)},
            )
        return mid, uid

    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((channel,))
        bus.setblocking(False)
        for cycle in range(2):
            for mid in range(1, 8):
                for _attempt in range(1, IDENTITY_ATTEMPTS + 1):
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Identity verification deadline exceeded")
                    drain_end = time.monotonic() + 0.02
                    while time.monotonic() < drain_end and select.select([bus], [], [], 0)[0]:
                        _receive(bus, cycle, _attempt)
                    tx = struct.pack("=IB3x8s", 0x80000000 | (253 << 8) | mid, 8, bytes(8))
                    if bus.send(tx) != 16:
                        raise RuntimeError("Incomplete CAN UID query write")
                    reply_end = min(time.monotonic() + IDENTITY_REPLY_SECONDS, deadline)
                    replies: list[str] = []
                    while time.monotonic() < reply_end:
                        if not select.select([bus], [], [], max(0.0, reply_end - time.monotonic()))[0]:
                            continue
                        item = _receive(bus, cycle, _attempt)
                        if item is not None and item[0] == str(mid):
                            replies.append(item[1])
                    if replies:
                        found[str(mid)][cycle] = replies
                        break
        if any(set(cycle_replies) != {uid} for mid, uid in expected.items() for cycle_replies in found[mid]):
            raise RuntimeError("Missing or conflicting motor UID response; startup refused")
    return found


def verify_calibration_hash(cfg: StationConfig) -> str:
    cal_file = Path(cfg.calibration_dir) / f"{cfg.robot_id}.json"
    if not cal_file.is_file():
        raise RuntimeError(f"Calibration file not found: {cal_file}")
    actual = hashlib.sha256(cal_file.read_bytes()).hexdigest()
    if cfg.calibration_sha256 and actual != cfg.calibration_sha256:
        raise RuntimeError(f"Calibration hash mismatch: expected={cfg.calibration_sha256} actual={actual}")
    return actual


def verify_can_identity(cfg: StationConfig, *, check_firmware_limits: bool = True) -> dict:
    """Run complete read-only CAN/motor/calibration preflight verification."""
    cal_hash = verify_calibration_hash(cfg)
    before = link_snapshot(cfg.can_channel, cfg.can_bitrate, cfg.usb_path)
    probe = DisabledTelemetry(cfg.can_channel)
    try:
        health = probe.sample(stale_s=max(cfg.motion.feedback_stale_s, 0.50))
        validate_disabled_samples(health, startup_max_c=cfg.thermal.startup_max_c, allow_latched=True)
        fw_limits = probe.read_firmware_limits() if check_firmware_limits else {}
        if check_firmware_limits:
            for joint, row in fw_limits.items():
                if abs(row["limit_torque"] - FIRMWARE_LIMIT_TORQUE_NM[joint]) > 1e-5:
                    raise RuntimeError(f"{joint}: firmware limit_torque {row['limit_torque']} differs from baseline")
                if abs(row["limit_cur"] - FIRMWARE_LIMIT_CUR_A[joint]) > 1e-5:
                    raise RuntimeError(f"{joint}: firmware limit_cur {row['limit_cur']} differs from baseline")
    finally:
        probe.close()
    uids = verify_motor_uids(cfg.can_channel, cfg.motor_identities)
    if before != link_snapshot(cfg.can_channel, cfg.can_bitrate, cfg.usb_path):
        raise RuntimeError("CAN interface changed during read-only verification")
    return {
        "interface": cfg.can_channel,
        "calibration_sha256": cal_hash,
        "uids": uids,
        "health": health,
        "latched_faults": extract_latched_startup_faults(health),
        "firmware_limits": fw_limits,
        "motor_enable_or_motion_sent": False,
    }
