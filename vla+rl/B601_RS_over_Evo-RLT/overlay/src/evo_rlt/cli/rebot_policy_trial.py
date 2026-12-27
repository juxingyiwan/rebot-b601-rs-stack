"""Follower-only Pi05 SFT policy rollout in the unified evo-rlt environment; no leader torque."""
import argparse,json,math,os,time,traceback
from pathlib import Path

from evo_rlt.adapters.lerobot.rebot.access import PROJECT_ROOT,require_hardware_available,runtime_runs_root


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--reset-seconds',type=float,default=0.)
    parser.add_argument('--policy-path',type=Path,default=None)
    parser.add_argument('--task',type=str,default=None)
    args=parser.parse_args(argv)
    if args.seconds<=0 or not math.isfinite(args.seconds):
        parser.error('Duration must be positive and finite')
    if args.episodes<1:
        parser.error('Episodes must be >= 1')
    if args.reset_seconds<0 or not math.isfinite(args.reset_seconds):
        parser.error('Reset seconds must be non-negative and finite')
    config=json.loads((PROJECT_ROOT/'configs/recording/cube2box_dual_can.json').read_text())
    model=(args.policy_path if args.policy_path is not None else Path(config['vla_path'])).expanduser()
    if not model.is_absolute():model=PROJECT_ROOT/model
    import json as _json
    _cfg_file=Path(model)/'config.json'
    _raw_cfg=_json.loads(_cfg_file.read_text()) if _cfg_file.is_file() else {}
    _is_raw_wall=_raw_cfg.get('model_type')=='qwen2_5_vl' and ('action_hidden_size' in _raw_cfg or 'experts' in _raw_cfg)
    _inferred_policy_type='wall_oss_05' if (_raw_cfg.get('type')=='wall_oss_05' or _is_raw_wall) else str(_raw_cfg.get('type') or 'pi05')
    task_str=args.task if args.task is not None else config.get('task','Grasp the cube to the bowl')
    plan=dict(active_roles=['follower'],leader_enabled=False,policy_type=_inferred_policy_type,policy_path=str(model),
        task=task_str,episode_count=args.episodes,seconds=args.seconds,reset_seconds=args.reset_seconds,fps=30,
        max_target_speed_deg_s=None,
        closing_against_object='native torque-limited compliant closing; not contact proof',
        soft_home_c=65.,driver_disable_c=70.,gravity_calibration_required=False,
        manual_enabled=False,rl_enabled=False,online_replay=False,training_eligible=True,
        before_enable='automatic camera/policy warmup while disabled; follower native safe_zero home on enable',
        after_episode='capture preview and return via native safe_zero home before disable')
    if not args.execute:print(json.dumps(plan,indent=2));return 0
    from evo_rlt.adapters.lerobot.record.terminal_keyboard import require_terminal
    require_terminal();require_hardware_available('policy_trial')
    if not (model/'config.json').is_file() or not (model/'model.safetensors').is_file():
        raise RuntimeError('Existing local SFT checkpoint required')
    os.chdir(PROJECT_ROOT);os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    folder=runtime_runs_root(PROJECT_ROOT)/'rebot_policy_trial'/str(time.time_ns());folder.mkdir(parents=True)
    print('POLICY_TRIAL_RUN '+str(folder),flush=True)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2))
    from evo_rlt.adapters.lerobot.rebot.maintenance import preflight
    health=preflight();(folder/'preflight.json').write_text(json.dumps(health,indent=2))
    if any(report['blockers'] for report in health.values()):
        raise RuntimeError('Both arms must be disabled and healthy before preparation')
    from evo_rlt.adapters.lerobot import register
    register()
    from evo_rlt.adapters.lerobot.record.runner import prepare_lerobot_runtime
    prepare_lerobot_runtime(background_episode_video_encoding=True)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from evo_rlt.adapters.lerobot.rebot.config import RebotFollowerConfig
    from evo_rlt.adapters.lerobot.embodiment import RecordingSessionConfig
    from evo_rlt.adapters.lerobot.record.backend import RecordConfig,DatasetRecordConfig,RLTRecordConfig,record
    from evo_rlt.adapters.lerobot.record.common import configure_logging
    setup=json.loads((PROJECT_ROOT/'configs/hardware/dual_rebot_record.json').read_text())
    cameras={c['alias']:OpenCVCameraConfig(index_or_path=c['port'],width=c['width'],height=c['height'],fps=c['fps'],fourcc=c['fourcc']) for c in setup['cameras']}
    from evo_rlt.adapters.lerobot import register
    register()
    policy=PreTrainedConfig.from_pretrained(model);policy.pretrained_path=model;policy.device='cuda'
    if policy.type not in ('pi05','wall_oss_05'):raise ValueError('Follower-only task supports pi05 or wall_oss_05 SFT models')
    repo_id='local/eval_rebot_pi05_cube2bowl' if policy.type=='pi05' else 'local/eval_rebot_wall_oss_05'
    cfg=RecordConfig(robot=RebotFollowerConfig(cameras=cameras),teleop=None,policy=policy,
        dataset=DatasetRecordConfig(repo_id=repo_id,single_task=plan['task'],root=folder/'dataset',
            fps=30,num_episodes=args.episodes,episode_time_s=args.seconds,reset_time_s=args.reset_seconds,push_to_hub=False,vcodec='h264'),
        session=RecordingSessionConfig(factory='evo_rlt.adapters.lerobot.rebot.follower_policy_trial:make_session',
            options=dict(output_dir=str(folder/'control'),episode_seconds=args.seconds)),
        input_backend='terminal',policy_sync_to_teleop=False,intervention_state_machine_enabled=False,
        rlt=RLTRecordConfig(enable=False,online_replay=False,start_in_teleop=False),vla_ref=False,
        require_episode_success_label=False,enable_episode_outcome_labeling=True,default_episode_success=None,
        play_sounds=False,communication_retry_timeout_s=0)
    configure_logging(folder/'record.log','INFO')
    try:record(cfg)
    except BaseException as exc:
        (folder/'failure.json').write_text(json.dumps(dict(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()),indent=2))
        raise
    (folder/'summary.json').write_text(json.dumps(dict(status='recording_completed',leader_enabled=False,
        active_roles=['follower'],physical_task_success='requires video/operator review',training_eligible=True),indent=2))
    print('POLICY_TRIAL_COMPLETE '+str(folder),flush=True)
    return 0
