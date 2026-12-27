"""Read-only validation of the dual-CAN recording plan; no robot factories."""
import importlib.util
import json
import logging
from pathlib import Path
import struct

from evo_rlt.adapters.lerobot.rebot.dual_control import KEYS, ManualProfile
from evo_rlt.adapters.lerobot.rebot.policy_frame import PolicyFrame, load_policy_frame
from evo_rlt.adapters.lerobot.rebot.registered_arm import registration


def local_path(value, root):
    path=Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(root)/path).resolve()


def recording_plan(args, root):
    root=Path(root)
    if args.phase_mode not in ('manual','always_vla','always_rl'):
        raise ValueError('Unknown deployment phase mode')
    policy_path=local_path(args.policy_path,root)
    policy=json.loads((policy_path/'config.json').read_text())
    def _vla_or_policy_kind(raw:dict)->str|None:
        if raw.get('type') is not None:
            return raw.get('type')
        if raw.get('model_type')=='qwen2_5_vl' and ('action_hidden_size' in raw or 'experts' in raw):
            return 'wall_oss_05'
        return None
    kind=_vla_or_policy_kind(policy)
    if kind not in ('pi05','wall_oss_05','rlt_ac'):
        raise ValueError('Dual-CAN entry supports pi05, wall_oss_05, and rlt_ac pretrained directories')
    rlt=kind=='rlt_ac'
    if not rlt and (args.online_replay or args.only_critical or args.start_with_teleop or args.vla_path or args.rl_token_path):
        raise ValueError('RLT paths/replay/critical collection require an rlt_ac policy')
    vla_path=local_path(args.vla_path or policy.get('vla_pretrained_path') or policy_path,root)
    vla=json.loads((vla_path/'config.json').read_text())
    vla_kind=_vla_or_policy_kind(vla)
    if vla_kind not in ('pi05','wall_oss_05'):
        raise ValueError('Expected a pi05 or wall_oss_05 VLA checkpoint')
    has_features=isinstance(vla.get('input_features'),dict) and isinstance(vla.get('output_features'),dict)
    if vla_kind=='pi05' and not has_features:
        raise ValueError('Expected the seven-state/seven-action pi05 checkpoint')
    if has_features and (vla['input_features'].get('observation.state',{}).get('shape')!=[7] or vla['output_features'].get('action',{}).get('shape')!=[7]):
        raise ValueError('Expected a seven-state/seven-action pi05 or wall_oss_05 checkpoint')
    token_path=None;normalize=False
    if rlt:
        token_path=local_path(args.rl_token_path or policy['rl_token_pretrained_path'],root)
        token=json.loads((token_path/'config.json').read_text())
        if token.get('type')!='rlt_token' or policy.get('action_dim')!=7 or policy.get('proprio_dim')!=7:
            raise ValueError('Expected seven-dimensional actor/encoder checkpoints')
        for key in ('rl_token_dim','rl_token_num_rl_tokens','token_pool_size'):
            if token.get(key)!=policy.get(key):raise ValueError('Actor/encoder mismatch: '+key)
        if local_path(token['vla_pretrained_path'],root)!=vla_path:
            raise ValueError('RL Token checkpoint references a different VLA; prepare a consistent deployment before recording')
        normalize=token.get('rl_token_normalize_encoder_output',False)
        if type(normalize) is not bool or normalize!=args.encoder_output_norm:
            raise ValueError('Encoder output LayerNorm differs from the recording plan; never toggle it only at inference')
        with (token_path/'model.safetensors').open('rb') as stream:
            size=struct.unpack('<Q',stream.read(8))[0]
            if not 0<size<16*1024*1024:raise ValueError('Invalid safetensors header')
            header=json.loads(stream.read(size))
        if any('encoder_out_norm.' in k for k in header)!=normalize:
            raise ValueError('Encoder output LayerNorm config/weight keys disagree')
    if args.only_critical and args.phase_mode!='manual':
        raise ValueError('Native critical-segment collection requires phase_mode=manual')
    arms={role:registration(role,root=root) for role in ('follower','leader')}
    setup_path=local_path(args.setup_json,root);setup=json.loads(setup_path.read_text())
    configured={a['alias']:a for a in setup['arms']}
    if set(configured)!={'follower','leader'}:raise ValueError('Setup must describe exactly two CAN B601 roles')
    for role,arm in arms.items():
        a=configured[role]
        if (a.get('type')!=('rebot_follower' if role=='follower' else 'rebot_leader') or a.get('port')!=arm['interface']
                or a.get('can_adapter')!='socketcan' or a.get('id')!=arm['robot_id']
                or (setup_path.parent/a['calibration_dir']).resolve()!=arm['calibration'].parent):
            raise ValueError('Setup differs from registered '+role)
    cameras={c['alias'] for c in setup['cameras']}
    if len(cameras)!=len(setup['cameras']):raise ValueError('Duplicate camera alias')
    expected={k.removeprefix('observation.images.') for k in vla['input_features'] if k.startswith('observation.images.')}
    if cameras!=expected:raise ValueError('Camera aliases differ from SFT image features')
    apply_zero_offset=getattr(args,'apply_zero_offset',True)
    if type(apply_zero_offset) is not bool:
        raise ValueError('apply_zero_offset must be a boolean')
    frame=load_policy_frame(root) if apply_zero_offset else load_policy_frame(root,apply_zero_offset=False)
    if args.zero_reference_sha256 and args.zero_reference_sha256!=frame.reference_sha256:
        raise ValueError('Recording plan is pinned to another hardware-zero reference')
    manual=None;manual_controller=None;blockers=[]
    if args.manual_profile:
        manual_path=local_path(args.manual_profile,root)
        if not manual_path.is_relative_to(root):raise ValueError('Manual profile must be a project asset')
        manual=json.loads(manual_path.read_text());arm=arms['leader']
        from evo_rlt.adapters.lerobot.rebot.guidance import SCHEMA, accepted_parameters
        if (manual.get('schema') not in ('evo-rlt.b601-manual-profile.v2',SCHEMA) or type(manual.get('commissioned')) is not bool
                or manual.get('backend')!='seeed_native'
                or type(manual.get('native_total_torque_bound_verified')) is not bool
                or manual.get('motor_identities')!=arm['motor_identities']
                or manual.get('calibration_sha256')!=arm['calibration_sha256']
                or manual.get('zero_reference_sha256')!=frame.reference_sha256):
            raise ValueError('Manual profile binding is invalid for this arm/zero')
        if manual['schema']==SCHEMA:
            from evo_rlt.adapters.lerobot.rebot.guidance_profile import read_profile,qualify
            manual=read_profile(manual_path,root=root)
            manual_controller=dict(accepted_parameters(),
                target_source='bounded_spring_deflection',gripper_mode=manual['gripper_mode'],
                gravity_scale_source='hardware_zero_model_control_bound_hands_off_run',
                calibration_run=manual.get('calibration_run'),gravity_feedforward_fades=True)
            if manual.get('dual_handoff_verified') is not True:
                logging.getLogger(__name__).warning('Ignoring dual_handoff_verified=False')
            if manual.get('gripper_workflow_verified') is not True:
                logging.getLogger(__name__).warning('Ignoring gripper_workflow_verified=False')
            try:
                qualified=qualify(manual,root=root)
                manual_controller['qualified_calibration']=qualified
            except (ValueError,OSError,KeyError,TypeError,RuntimeError) as exc:
                blockers.append('Deflection calibration: '+str(exc))
        else:
            profile=ManualProfile.from_dict(manual)
            manual_controller=dict(manual_kp=list(profile.kp),damping=list(profile.damping),
                gravity_scale=list(profile.gravity_scale),transition_seconds=profile.transition_seconds,
                target_source='capture_on_entry_follow_motion_capture_after_quiet' if profile.pose_hold.enabled else 'fresh_measured_pose',
                gravity_feedforward_fades=False,pose_hold=profile.pose_hold.summary())
        if not manual.get('commissioned'):
            logging.getLogger(__name__).warning('Ignoring manual commissioned=False')
        if manual.get('native_total_torque_bound_verified') is not True:
            logging.getLogger(__name__).warning('Ignoring native_total_torque_bound_verified!=True')
    if args.start_with_teleop and manual is None:
        raise ValueError('start-with-teleop requires a registered manual profile')
    from evo_rlt.adapters.lerobot.rebot.access import execution_status
    status=execution_status()
    if status.get('inhibited'):
        logging.getLogger(__name__).warning('Ignoring hardware runtime inhibit marker: %s', status.get('reason', 'inspection required'))
    native=importlib.util.find_spec('lerobot_robot_seeed_b601') is not None
    if not native:blockers.append('Native B601 hardware plugin is absent in this environment')
    if native and manual is not None:
        from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
        from evo_rlt.adapters.lerobot.rebot.gravity_reference import load_gravity_reference
        try:
            model=SeeedB601RSFollowerConfig(port=arms['leader']['interface'],cameras={}).gravity_urdf_path
            load_gravity_reference('leader',model,root=root)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            blockers.append('Gravity model reference: '+str(exc))
    for path in [policy_path,vla_path,token_path]:
        if path is not None and not (path/'model.safetensors').is_file():raise ValueError('Missing checkpoint weights: '+str(path))
    return dict(validation='configuration_only_no_hardware_access',configuration_valid=True,
                execution_ready=(len(blockers)==0),execution_blockers=blockers,live_hardware_checked=False,
                policy_type=kind,vla_type=vla_kind,policy_path=str(policy_path),vla_path=str(vla_path),
                rl_token_path=str(token_path) if token_path else None,
                encoder_output_norm=normalize,setup_json=str(setup_path),
                follower=arms['follower']['interface'],leader=arms['leader']['interface'],
                action_keys=list(KEYS),state_dim=7,action_dim=7,
                coordinates=frame.summary(),
                apply_zero_offset=apply_zero_offset,
                hardware_zero_reference_sha256=frame.reference_sha256,
                manual_profile_commissioned=bool(manual and manual['commissioned']),
                manual_controller=manual_controller,
                handoff_alignment_tolerance_deg=[5.]*7,
                native_driver_available=native,online_replay=args.online_replay,
                only_critical=args.only_critical,start_with_teleop=args.start_with_teleop,
                policy_sync_leader=bool(getattr(args, 'policy_sync_leader', True)),
                rtc_enabled=args.rtc,vla_ref=args.vla_ref,phase_mode=args.phase_mode,
                model_updates_during_recording=False)
