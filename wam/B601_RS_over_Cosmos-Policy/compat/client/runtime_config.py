"""The accepted real-v0 launch profile; no hardware imports or side effects."""
import ipaddress
import json
import math
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent

def parse_bool(value):
    if isinstance(value, bool):return value
    if value.lower() in ('true','1','yes'):return True
    if value.lower() in ('false','0','no'):return False
    raise ValueError('Expected true or false')

def validate_display_options(config):
    if type(config.get('display_data',True)) is not bool:
        raise ValueError('display_data must be true or false')
    ip,port=config.get('display_ip'),config.get('display_port')
    if (ip is None)!=(port is None):
        raise ValueError('Specify both display_ip and display_port for a remote Rerun viewer')
    if ip is not None and (not isinstance(ip,str) or not ip.strip()):
        raise ValueError('display_ip must be a nonempty host')
    if port is not None and (type(port) is not int or not 1<=port<=65535):
        raise ValueError('display_port must be within 1..65535')


def validate_startup_options(config):
    if type(config.get('startup_home',True)) is not bool:
        raise ValueError('startup_home must be true or false')
    speed=config.get('startup_gripper_speed_deg_s',60.)
    if type(speed) not in (int,float) or not math.isfinite(speed) or speed<=0:
        raise ValueError('startup_gripper_speed_deg_s must be finite and positive')

SMOOTHING_DEFAULTS = dict(smooth_actions=False, arm_speed_deg_s=20., arm_accel_deg_s2=60.,
                          gripper_speed_deg_s=60., gripper_accel_deg_s2=180.)

def validate_smoothing_options(config):
    if 'max_smoothing_time_ratio' in config:
        raise ValueError('max_smoothing_time_ratio was removed: smoothing preserves endpoints and extends time to respect derivative limits')
    if type(config.get('smooth_actions',False)) is not bool:
        raise ValueError('smooth_actions must be true or false')
    for name, default in SMOOTHING_DEFAULTS.items():
        if name == 'smooth_actions':continue
        value=config.get(name,default)
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError(name+' must be finite and positive')

def add_smoothing_arguments(parser, *, override=False):
    for name, default in SMOOTHING_DEFAULTS.items():
        parser.add_argument('--'+name.replace('_','-'),'--'+name,
                            type=parse_bool if name=='smooth_actions' else float,
                            default=None if override else default)

def validate_duration(config):
    duration=config.get('duration')
    if type(duration) is not int or duration<1:
        raise ValueError('duration must be a positive integer number of seconds')


def validate_execution_horizon(config):
    horizon=config.get('execution_horizon',8)
    if type(horizon) is not int or not 1<=horizon<=16:
        raise ValueError('execution_horizon must be an integer within 1..16')

TASK_FIELDS = {'profile', 'task', 'checkpoint_step', 'model_sha256', 'output_prefix', 'endpoint', 'server_port'}


def _default_config_path(root=ROOT):
    local = root / 'configs/real_v0.json'
    if local.is_file():
        return local
    return root.parents[1] / 'configs/real_v0.example.json'


def checkpoint_profile_paths(root=ROOT):
    task_dir = root / 'configs/tasks'
    if not task_dir.is_dir():
        task_dir = root.parents[1] / 'configs/tasks'
    return sorted(task_dir.glob('*.json')) + sorted((root/'configs/checkpoints').glob('*/*.json'))


def resolve_checkpoint_profile(path=None, checkpoint_step=None):
    source=Path(path or os.environ.get('B601_CLIENT_CONFIG') or _default_config_path()).resolve()
    if checkpoint_step is None:return source
    if type(checkpoint_step) is not int or checkpoint_step<1:
        raise ValueError('ckpt-step must be a positive training step number')
    current=load_profile(source,require_model=False)
    if current['checkpoint_step']==checkpoint_step:return source
    matches=[];available={current['checkpoint_step']}
    for candidate in checkpoint_profile_paths():
        profile=load_profile(candidate,require_model=False)
        if profile['task']!=current['task']:continue
        available.add(profile['checkpoint_step'])
        if profile['checkpoint_step']==checkpoint_step:matches.append(candidate.resolve())
    if len(matches)==1:return matches[0]
    if len(matches)>1:raise ValueError('Ambiguous checkpoint profiles for step '+str(checkpoint_step))
    raise ValueError('No deployed checkpoint at step '+str(checkpoint_step)+' for '+current['task']+
                     '; available steps: '+', '.join(map(str,sorted(available))))


def _is_loopback_http_endpoint(endpoint):
    if not isinstance(endpoint, str) or "<" in endpoint or ">" in endpoint:
        return False
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or not parsed.hostname:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None or not 1 <= port <= 65535:
        return False
    if parsed.hostname == "localhost":
        return True
    try:
        return ipaddress.ip_address(parsed.hostname).is_loopback
    except ValueError:
        return False


def load_profile(path=None, *, require_model=True, endpoint_override=None):
    source = Path(path or os.environ.get('B601_CLIENT_CONFIG') or _default_config_path())
    config = json.loads(source.read_text())
    if 'extends' in config:
        parent = config.pop('extends')
        if set(config) - TASK_FIELDS:
            raise ValueError('Task profiles may override only task/model/output identity')
        shared = json.loads((source.parent/parent).resolve().read_text())
        if 'extends' in shared:
            raise ValueError('Nested profile inheritance is not supported')
        config = {**shared, **config}
    if endpoint_override:
        config['endpoint'] = endpoint_override
    expected = {'schema_version':1, 'denoising_steps':5,
                'compress_requests':True, 'disable_action_filters':False}
    for name, value in expected.items():
        if type(config.get(name)) is not type(value) or config[name] != value:
            raise ValueError('Current real-v0 baseline changed: '+name)
    if config.get('execution_mode') != 'serial':
        raise ValueError('execution_mode must be serial; the asynchronous entry is archived')
    if not _is_loopback_http_endpoint(config.get('endpoint')):
        raise ValueError('Use a robot-local loopback HTTP tunnel endpoint (http://localhost:<port> or loopback IP)')
    if not isinstance(config.get('task'), str) or not config['task'].strip():
        raise ValueError('Specify the task from the deployed model bundle')
    if type(config.get('checkpoint_step')) is not int or config['checkpoint_step']<1:
        raise ValueError('checkpoint_step must be a positive integer')
    digest = config.get('model_sha256', '')
    if digest is None and require_model:
        raise ValueError('Task model is not configured: deploy '+config['task']+' and set model_sha256 in '+str(source))
    if digest is not None and (not isinstance(digest,str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('Invalid deployed model SHA256')
    validate_duration(config)
    validate_display_options(config)
    validate_startup_options(config)
    validate_smoothing_options(config)
    validate_execution_horizon(config)
    from recording_camera import validate_options
    validate_options(config.get('recording_camera', {}))
    return config

def episode_argv(config, output, *, preflight=False):
    validate_duration(config)
    if config.get('execution_mode') != 'serial':
        raise ValueError('execution_mode must be serial; the asynchronous entry is archived')
    args=[config['python'],'-u',str(ROOT/'episode.py'), '--preflight' if preflight else '--execute',
          '--execution-mode','serial']
    fields={'denoising_steps':'denoising-steps','endpoint':'endpoint','duration':'duration'}
    for name, flag in fields.items():args.extend(['--'+flag,str(config[name])])
    for name in ('compress_requests','disable_action_filters'):
        if config[name]:args.append('--'+name.replace('_','-'))
    args.extend(['--display-data',str(config.get('display_data',True)).lower()])
    args.extend(['--startup-home',str(config.get('startup_home',True)).lower(),
                 '--startup-gripper-speed-deg-s',str(config.get('startup_gripper_speed_deg_s',60.))])
    for name in ('display_ip','display_port'):
        if config.get(name) is not None:args.extend(['--'+name.replace('_','-'),str(config[name])])
    validate_smoothing_options(config)
    for name, default in SMOOTHING_DEFAULTS.items():
        value=config.get(name,default)
        args.extend(['--'+name.replace('_','-'),str(value).lower()])
    validate_execution_horizon(config)
    args.extend(['--execution-horizon',str(config.get('execution_horizon',8))])
    if config.get('save_wam_video',False):
        args.extend(['--save-wam-video','true','--wam-denoising-steps',str(config.get('wam_denoising_steps',1)),
                     '--wam-video-fps',str(config.get('wam_video_fps',2))])
    from robot_init import DEFAULTS,validate_options
    values=validate_options(config)
    if values['robot_init']:
        for name in DEFAULTS:args.extend(['--'+name.replace('_','-'),str(values[name]).lower()])
    if config.get('recording_camera', {}).get('enabled', False):
        args.extend(['--recording-camera-json', json.dumps(config['recording_camera'])])
    return args+['--output',str(output)]
