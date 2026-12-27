"""Serialize UID reads against periodic reports while the arm is disabled.

This is a transport precaution, not a relaxation of UID matching or a firmware
repair. The caller validates EVERY received UID, including during settling.
Only reporting is paused; no enable, target, zero, mode or fault-clear command.
"""
from contextlib import contextmanager
import select
import time

from .disabled_startup import StartupTelemetry, validate_disabled


@contextmanager
def paused_reports(interface, bus, receive_checked, *, check, emit):
    """Yield only after fresh disabled feedback and verified report silence.

receive_checked consumes one raw frame, raises on a conflicting UID or CAN
error, and returns True for an incoming periodic/status frame (type 2 or 24).
Restoration and fresh disabled feedback are required even after an exception.
"""
    check()
    probe = StartupTelemetry(interface)
    before = None
    restore_needed = False
    primary_error = None
    try:
        before = probe.sample()
        validate_disabled(before, allow_latched=True)
        check()
        restore_needed = True  # Set before the first potentially partial send.
        for mid in range(1, 8):
            check()
            probe._send(24, mid, bytes([1, 2, 3, 4, 5, 6, 0, 0]))
            time.sleep(.002)
        probe.close()
        probe = None
        # First drain acknowledged OFF commands/old periodic packets. All UID
        # frames still undergo strict validation; none count as a query reply.
        for settling in (True, False):
            end = time.monotonic() + .10
            frames = 0
            while time.monotonic() < end:
                check()
                if select.select([bus], [], [], max(0, end-time.monotonic()))[0]:
                    frames += 1
                    status = receive_checked()
                    if frames > 4096:
                        raise RuntimeError('Identity receive traffic exceeded bounded drain')
                    if not settling and status:
                        raise RuntimeError('Periodic reports continued after OFF; identity refused')
        emit('identity_reports_paused', interface=interface, disabled=True,
             quiet_seconds=.10, motor_enable_or_motion_sent=False)
        check()
        yield
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        if probe is not None:
            probe.close()
        if restore_needed:
            restore = None
            try:
                restore = StartupTelemetry(interface)
                after = restore.sample()  # Restores the known ON baseline.
                validate_disabled(after, allow_latched=True)
                if any(abs(after[i]['position_deg']-before[i]['position_deg']) > .5
                       for i in range(1, 8)):
                    raise RuntimeError('Arm moved during disabled identity transaction')
                # The raw socket remains open through restoration. Validate
                # queued/late UID packets too; periodic statuses are now allowed.
                end = time.monotonic() + .02
                frames = 0
                while time.monotonic() < end:
                    if select.select([bus], [], [], max(0, end-time.monotonic()))[0]:
                        receive_checked()
                        frames += 1
                        if frames > 4096:
                            raise RuntimeError('Identity restoration receive bound exceeded')
                emit('identity_reports_restored', interface=interface,
                     motors=after, disabled=True, motor_enable_or_motion_sent=False)
            except BaseException as exc:
                emit('identity_report_restore_failed', interface=interface, error=str(exc))
                if primary_error is None:
                    raise
                # Preserve the original mismatch and its raw evidence; attach
                # restoration failure rather than masking or clearing it.
                if hasattr(primary_error, 'add_note'):
                    primary_error.add_note('Report restoration also failed: '+str(exc))
            finally:
                if restore is not None:
                    restore.close()
