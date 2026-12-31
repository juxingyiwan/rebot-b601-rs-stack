"""Explicit query/native-home operations, with no runtime controller factory."""
import json
import time
from .access import PROJECT_ROOT, control_locks, require_hardware_available, runtime_runs_root
from .dual_session import ArmOwner, DualArmSession
from .registered_arm import registration, read_only_health


def home_owner(spec, emit, stop):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from .lifecycle import make_follower
    arm = registration(spec.role)
    config = SeeedB601RSFollowerConfig(id=arm['robot_id'], port=arm['interface'],
        can_adapter='socketcan', calibration_dir=arm['calibration'].parent, cameras={})
    return make_follower(config, emit, lock_owned=True, registered_role=spec.role,
        operation='home', startup_reason='explicit_home', stop_event=stop)


def preflight():
    require_hardware_available('read_only')
    from .registered_arm import IdentityMismatchError
    with control_locks():
        try:
            return {role: read_only_health(registration(role)) for role in ('follower', 'leader')}
        except IdentityMismatchError as exc:
            directory=runtime_runs_root(PROJECT_ROOT)/'rebot_preflight'/str(time.time_ns())
            directory.mkdir(parents=True,exist_ok=False)
            (directory/'identity_failure.json').write_text(json.dumps(dict(
                error=str(exc),evidence=exc.evidence,motion_admitted=False),indent=2)+'\n')
            exc.diagnostic_directory=str(directory)
            raise


def native_home(output_dir):
    require_hardware_available('home')
    # Both disabled health checks must pass before either motor owner starts.
    with control_locks() as _locks:
        reports = {r: read_only_health(registration(r)) for r in ('follower', 'leader')}
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir/'preflight.json').write_text(json.dumps(reports, indent=2)+'\n')
        if any(report['blockers'] for report in reports.values()):
            raise RuntimeError('Disabled preflight rejected; see '+str(output_dir/'preflight.json'))
    # DualArmSession reacquires and retains the project and cross-program leases.
    # Each owner re-verifies identity/disabled pose after acquisition, before enable.
    owners = [ArmOwner(r, registration(r)['interface'], home_owner,
                       factory_receives_stop=True) for r in ('follower', 'leader')]
    with DualArmSession(owners, output_dir=output_dir/'owners'):
        pass  # Startup native home, then verified shutdown home, then release.
    return dict(status='complete', log_directory=str(output_dir), runtime_controller_created=False)
