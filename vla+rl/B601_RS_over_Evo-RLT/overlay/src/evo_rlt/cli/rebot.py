"""Composition root for Rebot operations; importing it never accesses hardware."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='policy-trial':
        from .rebot_policy_trial import main as policy_main
        return policy_main(argv[1:])
    if argv and argv[0]=='record-trial':
        from .rebot_record_trial import main as trial_main
        return trial_main(argv[1:])
    if argv and argv[0] in ('validate', 'record'):
        from .rebot_record import record_main
        return record_main((['--validate'] if argv[0] == 'validate' else [])+argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Read both arms identity/disabled feedback; never enable')
    home = commands.add_parser('home', help='Native home only; no policy or manual torque')
    home.add_argument('--execute', action='store_true', required=True)
    home.add_argument('--supported', action='store_true', default=True,
                      help='Operator confirms fixed bases, external support and clear workspace')
    probe = commands.add_parser('probe-position', help='Fixed native position probe: leader shoulder/elbow <=0.5deg')
    probe.add_argument('--execute', action='store_true', help='Without this flag only print the fixed plan; no CAN')
    probe.add_argument('--supported', action='store_true', help='Operator is onsite; fixed bases and support ready')
    comp = commands.add_parser('probe-compensation', help='Bounded 5/10 percent native gravity A/B with position gains retained')
    comp.add_argument('--stage', choices=['low','sweep','baseline','clearance','load-hold','reference-dose','soft-hold'], default='low')
    comp.add_argument('--baseline', type=Path, help='Project acceptance run supplying stable low-dose CAN evidence')
    comp.add_argument('--execute', action='store_true')
    comp.add_argument('--supported', action='store_true')
    teleop = commands.add_parser('teleop-supported', help='Externally weight-supported teleoperation; model gravity OFF')
    teleop.add_argument('--execute', action='store_true')
    teleop.add_argument('--load-bearing-support', action='store_true', help='External support continuously bears master weight')
    teleop.add_argument('--seconds',type=float,default=30.)
    teleop.add_argument('--noninteractive',action='store_true',help='Bounded 5..10s commissioning without terminal input')
    official = commands.add_parser('probe-gravity-manual', help='Main-arm-only full official gravity hand-push/release acceptance')
    handoff=commands.add_parser('probe-handoff',help='Recorded-pose dual-arm switch; optional supervised hand following, no policy')
    handoff.add_argument('--empty-grippers',action='store_true',help='Operator confirms both jaws are empty and pinch area clear')
    handoff.add_argument('--gripper-guidance',action='store_true',help='Explicit empty-jaw hand trial; leader passive damping, follower position, registered gripper motor -1..270 degrees')
    handoff.add_argument('--free-range',action='store_true',help='Use shared physical arm limits, without the small trial excursion envelope; gripper stays held')
    handoff.add_argument('--hand-guidance',action='store_true',help='Single-cycle small-motion hand following; requires phase push/released acknowledgements')
    handoff.add_argument('--elbow-excursion-deg',type=float,choices=[3.,12.],default=3.)
    handoff.add_argument('--start-at-zero',action='store_true',help='After normal native home, enter hand guidance at zero without automatic raised-pose approach')
    handoff.add_argument('--execute',action='store_true')
    handoff.add_argument('--supported',action='store_true')
    handoff.add_argument('--calibration-run',type=Path)
    handoff.add_argument('--cycles',type=int,choices=[1,2],default=1)
    handoff.add_argument('--thermal-capture-c',type=float,choices=[53.,55.,65.],default=65.)
    handoff.add_argument('--accept-current-zero-once',action='store_true',help='Explicit one-run startup-home exception; verify stationary current zero before direct entry')
    official.add_argument('--accept-current-zero-once',action='store_true',help='Explicit one-run startup-home exception for supported free guidance; shutdown home remains enabled')
    official.add_argument('--execute', action='store_true')
    official.add_argument('--supported', action='store_true', help='Operator is onsite with clear workspace and emergency stop')
    official.add_argument('--calibration-run', type=Path, help='Recompute qualified same-machine hardware/control-bound data; no pose, source-version or age expiry')
    official.add_argument('--free', action='store_true', help='Continuous operator-chosen directions/amplitudes within shared hardware limits; no fixed gesture schedule')
    official.add_argument('--deflection',action='store_true',help='Experimental position-supported guidance; requires --free, does not certify release sensing')
    official.add_argument('--light-drag',action='store_true',help='Lighter shoulder/elbow candidate; requires --deflection; retains native stiffness and positive damping')
    support=commands.add_parser('probe-gravity-support',help='One recorded pose: native-position, zero-feedforward support measurement')
    support.add_argument('--pose',choices=['middle','bent','raised'],required=True)
    support.add_argument('--execute',action='store_true')
    support.add_argument('--supported',action='store_true')
    manual_command = commands.add_parser('gravity-manual-command', help='Acknowledge the current manual experiment phase without touching CAN')
    manual_command.add_argument('--directory', type=Path, required=True)
    manual_command.add_argument('--action', choices=['push','released','home','clear'], required=True)
    commands.add_parser('verify', help='Offline regression under a kernel CAN-deny filter')
    commands.add_parser('status', help='Show execution gates and current registered identities without CAN')
    gravity_audit = commands.add_parser('gravity-audit', help='Read-only gravity/reference audit; never enables')
    gravity_audit.add_argument('--role', choices=['follower','leader'], default='leader')
    gravity_audit.add_argument('--hardware', action='store_true', help='Query disabled feedback; no enable')
    gravity_audit.add_argument('--contact', choices=['unknown','load-bearing','clear'], default='unknown')
    calibration = commands.add_parser('gravity-calibrate', help='Offline coordinate/paired-PD fit; never accesses CAN or commissions a profile')
    calibration.add_argument('--role', choices=['follower','leader'], default='leader')
    calibration.add_argument('--dataset', type=Path, help='Project-owned calibration input; omitted: write an unfilled template')
    args = parser.parse_args(argv)
    if args.command=='probe-handoff':
        from evo_rlt.adapters.lerobot.rebot.handoff_probe import plan,execute
        if not args.execute:
            print(json.dumps(plan(args.cycles,args.thermal_capture_c,args.hand_guidance,args.start_at_zero,args.elbow_excursion_deg,args.free_range,args.gripper_guidance),indent=2));return 0
        if args.gripper_guidance and not args.empty_grippers:
            parser.error('Gripper guidance execution requires --empty-grippers')
        if not args.supported or args.calibration_run is None:
            parser.error('probe-handoff requires onsite confirmation and a fresh hands-off calibration')
        report=execute(ROOT/'runs/rebot_handoff'/str(time.time_ns()),args.calibration_run,
            accept_current_zero_once=args.accept_current_zero_once,cycles=args.cycles,thermal_capture=args.thermal_capture_c,
            hand_guidance=args.hand_guidance,start_at_zero=args.start_at_zero,elbow_excursion=args.elbow_excursion_deg,free_range=args.free_range,gripper_guidance=args.gripper_guidance)
        print(json.dumps(report,indent=2))
        return 0 if report['acceptance_passed'] else 1
    if args.command=='probe-gravity-support':
        from evo_rlt.adapters.lerobot.rebot.support_probe import load
        from evo_rlt.adapters.lerobot.rebot.official_basic import execute
        if not args.execute:
            print(json.dumps(load(args.pose).plan(),indent=2));return 0
        if not args.supported:parser.error('probe-gravity-support --execute requires --supported')
        report=execute(ROOT/'runs/rebot_gravity_support'/str(time.time_ns()),support_pose=args.pose)
        print(json.dumps(report,indent=2))
        return 0 if report['execution_passed'] and report['effects'].get('measurement_qualified') else 1
    if args.command == 'gravity-manual-command':
        from evo_rlt.adapters.lerobot.rebot.manual_control import operator_command
        print(json.dumps(operator_command(args.directory,args.action),indent=2))
        return 0
    if args.command == 'probe-gravity-manual':
        from evo_rlt.adapters.lerobot.rebot.official_basic import plan,execute
        if args.deflection and not args.free:parser.error('--deflection requires --free')
        if args.light_drag and not args.deflection:parser.error('--light-drag requires --deflection')
        if not args.execute:
            print(json.dumps(plan(free=args.free,deflection=args.deflection,light_drag=args.light_drag),indent=2));return 0
        if not args.supported:
            parser.error('probe-gravity-manual --execute requires --supported')
        report=execute(ROOT/'runs/rebot_gravity_manual'/str(time.time_ns()),calibration_run=args.calibration_run,free=args.free,deflection=args.deflection,light_drag=args.light_drag,
            accept_current_zero_once=args.accept_current_zero_once)
        print(json.dumps(report,indent=2))
        return 0 if (report['execution_passed'] if args.free else report['passed']) else 1
    if args.command == 'gravity-calibrate':
        from evo_rlt.adapters.lerobot.rebot.gravity_calibration import run
        try: report = run(args.dataset, role=args.role)
        except (ValueError, OSError) as exc: parser.error(str(exc))
        directory = ROOT/'runs/rebot_gravity_calibration'/str(time.time_ns())
        directory.mkdir(parents=True, exist_ok=False)
        name = 'template.json' if args.dataset is None else 'summary.json'
        output = directory/name
        output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(dict(output=str(output), report=report), indent=2))
        return 0 if args.dataset is None or report['candidate_fit_valid'] else 2
    if args.command == 'teleop-supported':
        from evo_rlt.adapters.lerobot.rebot.supported_teleop import plan,execute
        try:summary=plan(args.seconds)
        except ValueError as exc:parser.error(str(exc))
        if not args.execute:
            print(json.dumps(summary,indent=2));return 0
        if not args.load_bearing_support:
            parser.error('teleop-supported --execute requires --load-bearing-support')
        if args.noninteractive and args.seconds>10:
            parser.error('Noninteractive commissioning is limited to 10 seconds')
        report=execute(ROOT/'runs/rebot_teleop_supported'/str(time.time_ns()),
                       seconds=args.seconds,noninteractive=args.noninteractive)
        print(json.dumps(report,indent=2))
        return 0 if (report['loop_and_shutdown_passed'] if args.noninteractive else report['passed']) else 1
    if args.command == 'probe-position':
        from evo_rlt.adapters.lerobot.rebot.position_probe import execute_probe, AMPLITUDE_DEG, DURATION_S
        if not args.execute:
            print(json.dumps(dict(execute=False, role='leader', amplitude_deg=AMPLITUDE_DEG,
                duration_s=DURATION_S, position_gains='unchanged native', gravity=False,
                exit='verified native home on both arms before disable'), indent=2))
            return 0
        if not args.supported:
            parser.error('probe-position --execute requires --supported')
        report = execute_probe(ROOT/'runs/rebot_acceptance'/('position_probe_'+str(time.time_ns())))
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 1
    if args.command == 'probe-compensation':
        from evo_rlt.adapters.lerobot.rebot.compensation_probe import execute_compensation, plan_summary
        if not args.execute:
            print(json.dumps(plan_summary(stage=args.stage), indent=2))
            return 0
        if not args.supported:
            parser.error('probe-compensation --execute requires --supported')
        if args.stage=='sweep' and args.baseline is None:
            parser.error('Full compensation sweep requires --baseline from a completed stable low-dose run')
        report = execute_compensation(ROOT/'runs/rebot_acceptance'/('compensation_probe_'+str(time.time_ns())),stage=args.stage,baseline=args.baseline)
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 1
    if args.command == 'verify':
        from .rebot_verify import verify
        return verify()
    if args.command == 'gravity-audit':
        from evo_rlt.adapters.lerobot.rebot.gravity_audit import audit_gravity
        report = audit_gravity(args.role, hardware=args.hardware, contact=args.contact)
        directory = ROOT/'runs/rebot_gravity_audit'/str(time.time_ns())
        directory.mkdir(parents=True, exist_ok=False)
        report['output_directory'] = str(directory)
        (directory/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
        return 0
    from evo_rlt.adapters.lerobot.rebot.access import execution_status
    if args.command == 'status':
        from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
        from evo_rlt.adapters.lerobot.rebot.policy_frame import load_policy_frame
        print(json.dumps(dict(execution=execution_status(), coordinates=load_policy_frame().summary(),
            arms={r: registration(r) for r in ('follower', 'leader')}), indent=2, default=str))
        return 0
    from evo_rlt.adapters.lerobot.rebot.maintenance import native_home, preflight
    try:
        if args.command == 'check':
            report = preflight()
            print(json.dumps(report, indent=2))
            return 2 if any(r['blockers'] for r in report.values()) else 0
        from evo_rlt.adapters.lerobot.rebot.access import runtime_runs_root
        report = native_home(runtime_runs_root(ROOT)/'rebot_homing'/str(time.time_ns()))
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
