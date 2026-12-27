import argparse
from datetime import datetime
import json
import math
import os
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]


def record_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--validate', action='store_true')
    mode.add_argument('--execute', action='store_true', help='Move BOTH arms, starting with native prehome')
    parser.add_argument('--config', type=Path, help='Project recording plan JSON; CLI options override it')
    parser.add_argument('--policy-path', type=Path)
    parser.add_argument('--vla-path', type=Path)
    parser.add_argument('--rl-token-path', type=Path)
    parser.add_argument('--setup-json',type=Path,default=Path('configs/hardware/dual_rebot_record.json'))
    parser.add_argument('--data-root',type=Path,default=Path('runs/datasets'))
    parser.add_argument('--dataset-tag',default='dual')
    parser.add_argument('--fixed-dataset-dir', action=argparse.BooleanOptionalAction, default=False,
                        help='Write to data_root/dataset_tag directly, archiving any completed prior run to data_root/rounds/rXX_<YYYYMMDD_HHMMSS>/dataset')
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=False,
                        help='Resume appending episodes into existing data_root/dataset_tag in place (requires --fixed-dataset-dir) instead of archiving it into a new round')
    parser.add_argument('--online-replay',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--only-critical',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--start-with-teleop',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--vla-ref',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--rtc',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--phase-mode',choices=('manual','always_vla','always_rl'),default='manual')
    parser.add_argument('--rlt-toggle-key',default='r')
    parser.add_argument('--double-tap-window-s',type=float,default=.6)
    parser.add_argument('--encoder-output-norm',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--apply-zero-offset',action=argparse.BooleanOptionalAction,default=True,
                        help='Apply legacy pre-rezero offset from current_zero_20261119.json; set false for tasks collected in current hardware zero frame such as screw_bulb')
    parser.add_argument('--zero-reference-sha256')
    parser.add_argument('--repo-id')
    parser.add_argument('--task', default='Pick the cube and place it in the bowl')
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--episode-seconds', type=float, default=10)
    parser.add_argument('--reset-seconds', type=float, default=30)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--keyboard-source', choices=('terminal', 'desktop'), default='terminal',
                        help='terminal reads this focused terminal directly; desktop uses the legacy global hook')
    parser.add_argument('--manual-profile', type=Path, help='Project-owned, commissioned profile; enables native SPACE HIL')
    parser.add_argument('--policy-sync-leader', action=argparse.BooleanOptionalAction, default=False,
                        help='Continuously mirror policy targets on leader arm; when false (default), leader stays in standby and auto-aligns with table-clearance guard on SPACE')
    preliminary=argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--config',type=Path)
    config_arg,_=preliminary.parse_known_args(argv)
    if config_arg.config:
        path=config_arg.config.expanduser()
        if not path.is_absolute():path=ROOT/path
        defaults=json.loads(path.read_text())
        if defaults.pop('schema',None)!='evo-rlt.dual-can-recording-plan.v1':parser.error('Unknown recording plan schema')
        allowed={a.dest for a in parser._actions}-{'validate','execute','config','help'}
        if set(defaults)-allowed:parser.error('Unknown/forbidden plan keys: '+str(sorted(set(defaults)-allowed)))
        booleans={'online_replay','only_critical','start_with_teleop','vla_ref','rtc',
                  'encoder_output_norm','policy_sync_leader','fixed_dataset_dir','resume','apply_zero_offset'}
        if any(k in defaults and type(defaults[k]) is not bool for k in booleans):
            parser.error('Recording plan boolean values must be JSON true/false')
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if not (type(args.fps) is int and type(args.episodes) is int and 1 <= args.fps <= 30 and args.episodes > 0 and args.episode_seconds > 0 and args.reset_seconds >= 0
            and math.isfinite(args.episode_seconds) and math.isfinite(args.reset_seconds)):
        parser.error('Invalid episode/fps/reset bounds')
    if args.policy_path is None:parser.error('--policy-path or a plan with policy_path is required')
    if not (0<args.double_tap_window_s<=2.) or len(args.rlt_toggle_key)!=1 or args.rlt_toggle_key in ' psf':
        parser.error('Invalid/conflicting outcome key or double-tap window')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',args.dataset_tag):parser.error('Invalid dataset tag')
    if args.resume and not args.fixed_dataset_dir:
        parser.error('--resume requires --fixed-dataset-dir')
    from evo_rlt.cli.rebot_plan import local_path,recording_plan
    policy_path = local_path(args.policy_path,ROOT)
    if not (policy_path/'config.json').is_file():
        parser.error('Policy must be an existing local pretrained directory')
    manual_path = local_path(args.manual_profile,ROOT) if args.manual_profile else None
    os.chdir(ROOT)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    try:
        plan=recording_plan(args,ROOT)
    except (ValueError,KeyError,OSError,TypeError) as exc:
        parser.error(str(exc))
    debug_redirect = bool(os.environ.get('EVO_RLT_DEBUG_LOG_DIR', '').strip()) and local_path(args.data_root, ROOT).is_relative_to(ROOT / 'runs')
    plan['resume'] = bool(args.resume)
    existing_eps = 0
    if args.resume:
        from evo_rlt.cli.exp_cycle import is_valid_completed_dataset
        resume_target = local_path(args.data_root, ROOT) / args.dataset_tag
        resume_valid, existing_eps = is_valid_completed_dataset(resume_target)
        plan['resume_dataset_dir'] = str(resume_target)
        plan['resume_existing_episodes'] = existing_eps
        if debug_redirect:
            plan['execution_blockers'].append('Cannot --resume while EVO_RLT_DEBUG_LOG_DIR debug redirection is active')
        if not resume_valid:
            plan['execution_blockers'].append(f'Cannot --resume: no completed dataset (>=1 episode) at {resume_target}')
        elif args.online_replay and not (resume_target / 'online_replay' / 'chunk_transitions_train.pt').is_file():
            plan['execution_blockers'].append(
                f'Cannot --resume with --online-replay: missing {resume_target / "online_replay" / "chunk_transitions_train.pt"}'
            )
        plan['execution_ready'] = len(plan['execution_blockers']) == 0
    if args.validate:
        plan.update(manual_enabled=plan['manual_profile_commissioned'], keyboard_source=args.keyboard_source)
        print(json.dumps(plan,indent=2))
        return 0
    if plan['execution_blockers']:
        parser.error('; '.join(plan['execution_blockers']))
    from evo_rlt.adapters.lerobot.record.runner import prepare_lerobot_runtime
    # Match the established recorder's dataset metadata/video compatibility setup.
    is_rlt=plan['policy_type']=='rlt_ac'
    prepare_lerobot_runtime(intervention_toggle_key=' ', background_episode_video_encoding=True,
        double_tap_episode_outcome_key=args.rlt_toggle_key if is_rlt and not args.only_critical and args.keyboard_source=='desktop' else None,
        double_tap_episode_outcome_window_s=args.double_tap_window_s)
    from evo_rlt.adapters.lerobot import register
    register()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from evo_rlt.adapters.lerobot.rebot.config import RebotFollowerConfig, RebotLeaderConfig
    from evo_rlt.adapters.lerobot.embodiment import RecordingSessionConfig
    from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
    from evo_rlt.adapters.lerobot.record.backend import RecordConfig, DatasetRecordConfig, RLTRecordConfig, record
    arm = registration('follower')
    setup = json.loads(Path(plan['setup_json']).read_text())
    cameras = {c['alias']: OpenCVCameraConfig(index_or_path=c['port'], width=c['width'], height=c['height'],
                  fps=c['fps'], fourcc=c['fourcc']) for c in setup['cameras']}
    robot = RebotFollowerConfig(cameras=cameras)
    teleop = RebotLeaderConfig()
    policy = PreTrainedConfig.from_pretrained(policy_path)
    policy.pretrained_path, policy.device = policy_path, args.device
    if is_rlt:
        policy.vla_pretrained_path=plan['vla_path']
        policy.rl_token_pretrained_path=plan['rl_token_path']
        policy.phase_mode=args.phase_mode
    from evo_rlt.adapters.lerobot.rebot.access import runtime_runs_root
    data_root = runtime_runs_root(ROOT)/'datasets' if debug_redirect else local_path(args.data_root, ROOT)
    if args.fixed_dataset_dir and not debug_redirect:
        output = data_root / args.dataset_tag
        if args.resume:
            print(f"[原地续采] 在现有数据集 {output}（已有 {existing_eps} 集）后追加 {args.episodes} 集（同一轮，不新建轮次）", flush=True)
        else:
            from evo_rlt.cli.exp_cycle import rotate_dataset_slot
            rot = rotate_dataset_slot(data_root, slot_name=args.dataset_tag)
            if rot['action'] == 'archived':
                print(f"[实验归档] 上一轮采集数据已自动归档至 {rot['round']}: {rot['dest']} ({rot['episodes']} 集)", flush=True)
            elif rot['action'] == 'cleaned_empty':
                print(f"[实验清理] 已自动清除上一轮未落盘的空目录: {rot['path']}", flush=True)
    else:
        output = data_root/f'{args.dataset_tag}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
    repo_id = args.repo_id or 'local/eval_rebot'
    cfg = RecordConfig(robot=robot, teleop=teleop, policy=policy,
        dataset=DatasetRecordConfig(repo_id=repo_id, single_task=args.task, root=output,
            fps=args.fps, num_episodes=args.episodes, episode_time_s=args.episode_seconds,
            reset_time_s=args.reset_seconds, push_to_hub=False, vcodec='h264'),
        session=RecordingSessionConfig(factory='evo_rlt.adapters.lerobot.rebot.session:make_session',
            options=dict(manual_mode='commissioned' if manual_path else 'disabled',
                         manual_profile=str(manual_path) if manual_path else None,
                         policy_sync_leader=args.policy_sync_leader,
                         apply_zero_offset=args.apply_zero_offset)),
        input_backend=args.keyboard_source,
        policy_sync_to_teleop=True, policy_sync_parallel=False,
        intervention_state_machine_enabled=manual_path is not None, intervention_toggle_key=' ',
        rlt=RLTRecordConfig(enable=is_rlt,online_replay=args.online_replay,phase_mode=args.phase_mode,
            rl_phase_key=args.rlt_toggle_key,skip_prefix_recording=args.only_critical,
            rl_phase_key_toggles_episode=args.only_critical,start_in_teleop=args.start_with_teleop,
            rl_phase_double_tap_window_s=args.double_tap_window_s,rtc_enabled=args.rtc,
            chunk_length=policy.chunk_length if is_rlt else 10,chunk_exec_steps=int(getattr(policy,'chunk_exec_steps',25)) if is_rlt else 25),
        vla_ref=args.vla_ref,require_episode_success_label=is_rlt or args.online_replay,
        play_sounds=False, communication_retry_timeout_s=0,
        enable_episode_outcome_labeling=True, default_episode_success=None,
        resume=args.resume)
    from evo_rlt.adapters.lerobot.record.common import configure_logging
    configure_logging(output.with_suffix('.log'),'INFO')
    record(cfg)
    return 0
