"""User-run focused-terminal empty VLA/human/VLA recording commissioning."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from evo_rlt.adapters.lerobot.rebot.access import PROJECT_ROOT,require_hardware_available
from evo_rlt.adapters.lerobot.rebot.handoff_probe import PROFILE
from evo_rlt.adapters.lerobot.rebot.guidance_profile import read_profile,qualify
from evo_rlt.adapters.lerobot.rebot.record_trial import trial_limits,confirm_enter
from evo_rlt.adapters.lerobot.rebot.thermal_policy import RECORDING_READY_C,CALIBRATION_START_C,START_UPPER_EXCLUSIVE_C


def qualify_source(source):
    source=Path(source).resolve()
    if source.parent!=PROJECT_ROOT/'runs/rebot_gravity_manual':raise ValueError('Same-project calibration required')
    data=read_profile(PROFILE);data['calibration_run']=str(source.relative_to(PROJECT_ROOT))
    qualify(data)
    return data['calibration_run']


def recent_calibration():
    parent=PROJECT_ROOT/'runs/rebot_gravity_manual'
    rejected=[]
    for source in sorted(parent.glob('*'),key=lambda p:p.name,reverse=True):
        try:selected=qualify_source(source)
        except (ValueError,OSError,KeyError,TypeError,RuntimeError) as exc:
            rejected.append(f'{source.name}: {exc}')
            continue
        print('复用已合格的同机标定：'+selected+'，不重新标定。',flush=True)
        return selected
    print('重标定原因：没有找到硬件、零位、机械模型及控制参数一致的成功纯自动标定（不按姿态、代码版本或时间作废）。'+
        (' 最近记录：'+rejected[0] if rejected else ' 当前没有标定记录。'),flush=True)
    return None


def wait_for_recording_cool(source):
    """A passed calibration stays reusable while the DISABLED arms cool."""
    from evo_rlt.adapters.lerobot.rebot.maintenance import preflight
    qualify_source(PROJECT_ROOT/source)
    while True:
        state=preflight()
        if any(s['blockers'] for s in state.values()):
            raise RuntimeError('Disabled recording preflight failed; inspect identities/feedback')
        peak=max(float(m['temperature_c']) for s in state.values() for m in s['samples'][-1].values())
        if peak<=RECORDING_READY_C:
            qualify_source(PROJECT_ROOT/source)
            return
        print(f'标定有效；两臂保持禁用，当前最高{peak:.0f}°C，等待降到{RECORDING_READY_C:g}°C再进入录制预回零（启动须低于{START_UPPER_EXCLUSIVE_C:g}°C），不重复标定。',flush=True)
        time.sleep(20.)


def automatic_calibration(folder):
    from evo_rlt.adapters.lerobot.rebot.maintenance import preflight,native_home
    from evo_rlt.adapters.lerobot.rebot.manual_control import operator_command
    print('没有可复用的合格同机标定。先双臂标准回零禁用，再仅主臂自动标定约3分钟；这段请勿触碰，两臂路径保持清空。',flush=True)
    def wait_cool():
        while True:
            state=preflight()
            if any(s['blockers'] for s in state.values()):raise RuntimeError('Disabled preflight failed; inspect registered identities/feedback')
            peak=max(float(m['temperature_c']) for s in state.values() for m in s['samples'][-1].values())
            if peak<=CALIBRATION_START_C:return
            print(f'两臂保持禁用，当前最高{peak:.0f}°C；自然冷却到{CALIBRATION_START_C:g}°C再标定。',flush=True);time.sleep(20.)
    wait_cool()
    # A disabled pose can leave the probe's strict parked envelope. Use the
    # existing maintenance-home lifecycle BEFORE acquiring any probe scope.
    home=native_home(folder/'calibration_prehome')
    (folder/'calibration_prehome_summary.json').write_text(json.dumps(home,indent=2))
    wait_cool()  # Homing itself must not consume the calibration heat margin.
    log=folder/'calibration.log';returned=set();source=None
    with log.open('w',buffering=1) as output:
        child=subprocess.Popen([sys.executable,'-u','scripts/rebot.py','probe-gravity-manual',
            '--free','--deflection','--light-drag','--execute','--supported'],cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
        last=None
        while child.poll() is None:
            text=log.read_text(errors='replace');found=re.findall(r'^MANUAL_RUN (.+)$',text,re.M)
            if found:
                source=Path(found[-1]);path=source/'status.json'
                if path.exists():
                    s=json.loads(path.read_text())
                    if s['phase']!=last:
                        print('标定阶段：'+s['phase'],flush=True);last=s['phase']
                    key=(s['phase'],s.get('token'))
                    if s['phase'] in ('ready_free','captured_hold','fault_hold') and 'home' in s['allowed_actions'] and key not in returned:
                        operator_command(source,'home');returned.add(key)
            time.sleep(.2)
    if child.returncode!=0 or source is None:
        raise RuntimeError('Automatic calibration did not pass; see '+str(log))
    source=qualify_source(source)
    print('标定合格，主臂已回零禁用。接下来加载VLA；加载和预热期间两臂保持禁用。',flush=True)
    return source


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--supported',action='store_true')
    parser.add_argument('--empty-grippers',action='store_true')
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--calibration-run',type=Path)
    args=parser.parse_args(argv);limits=trial_limits(args.seconds)
    recording=json.loads((PROJECT_ROOT/'configs/recording/cube2box_dual_can.json').read_text())
    policy_path=Path(recording['vla_path']).expanduser()
    if not policy_path.is_absolute():policy_path=PROJECT_ROOT/policy_path
    cfg_file=policy_path/'config.json'
    raw_cfg=json.loads(cfg_file.read_text()) if cfg_file.is_file() else {}
    is_raw_wall=raw_cfg.get('model_type')=='qwen2_5_vl' and ('action_hidden_size' in raw_cfg or 'experts' in raw_cfg)
    inferred_policy_type='wall_oss_05' if (raw_cfg.get('type')=='wall_oss_05' or is_raw_wall) else str(raw_cfg.get('type') or 'pi05')
    plan=dict(limits,policy_path=str(policy_path),policy_type=inferred_policy_type,episode_count=1,dataset_fps=30,
        start_with_teleop=False,online_replay=False,only_critical=False,rl_enabled=False,
        native_recorder=True,keyboard_source='terminal',keys=dict(space='toggle VLA/human',s='save success',f='save failure',escape='end'),
        pre_record_cooling_to_c=RECORDING_READY_C,
        calibration='reuse hardware/control-bound successful same-host evidence without pose/source-version/age expiry; otherwise native dual prehome and main-only calibration',
        confirmations='Enter before calibration/prepare; Enter after model warmup while disabled; Enter after hands clear before normal home; 65 C thermal home is automatic')
    if not args.execute:print(json.dumps(plan,indent=2));return 0
    if not args.supported:parser.error('Trial needs --supported')
    from evo_rlt.adapters.lerobot.record.terminal_keyboard import require_terminal
    require_terminal();require_hardware_available('recording_trial')
    if not (policy_path/'config.json').is_file() or not (policy_path/'model.safetensors').is_file():
        parser.error('Existing local SFT checkpoint is required')
    os.chdir(PROJECT_ROOT);os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    folder=PROJECT_ROOT/'runs/rebot_record_trial'/str(time.time_ns());folder.mkdir(parents=True)
    print('RECORD_TRIAL_RUN '+str(folder),flush=True)
    (folder/'plan.json').write_text(json.dumps(plan,indent=2))
    try:
        source=qualify_source(args.calibration_run) if args.calibration_run else recent_calibration()
        if source is None:source=automatic_calibration(folder)
        (folder/'qualified_calibration.json').write_text(json.dumps(dict(source=source),indent=2))
    except BaseException as exc:
        (folder/'failure.json').write_text(json.dumps(dict(phase='calibration_preparation',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()),indent=2))
        raise
    from evo_rlt.adapters.lerobot import register
    register()
    from evo_rlt.adapters.lerobot.record.runner import prepare_lerobot_runtime
    prepare_lerobot_runtime(intervention_toggle_key=' ',background_episode_video_encoding=True)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from evo_rlt.adapters.lerobot.rebot.config import RebotFollowerConfig,RebotLeaderConfig
    from evo_rlt.adapters.lerobot.embodiment import RecordingSessionConfig
    from evo_rlt.adapters.lerobot.record.backend import RecordConfig,DatasetRecordConfig,RLTRecordConfig,record
    from evo_rlt.adapters.lerobot.record.common import configure_logging
    setup=json.loads((PROJECT_ROOT/'configs/hardware/dual_rebot_record.json').read_text())
    cameras={c['alias']:OpenCVCameraConfig(index_or_path=c['port'],width=c['width'],height=c['height'],fps=c['fps'],fourcc=c['fourcc']) for c in setup['cameras']}
    from evo_rlt.adapters.lerobot import register
    register()
    policy=PreTrainedConfig.from_pretrained(policy_path);policy.pretrained_path=policy_path;policy.device='cuda'
    if policy.type not in ('pi05','wall_oss_05'):raise ValueError('Empty handoff trial uses only an existing SFT VLA (pi05 or wall_oss_05), no actor/RL phase')
    cfg=RecordConfig(robot=RebotFollowerConfig(cameras=cameras),teleop=RebotLeaderConfig(),policy=policy,
        dataset=DatasetRecordConfig(repo_id='local/eval_rebot_handoff_trial',single_task=recording['task'],root=folder/'dataset',
            fps=30,num_episodes=1,episode_time_s=args.seconds,reset_time_s=0,push_to_hub=False,vcodec='h264'),
        session=RecordingSessionConfig(factory='evo_rlt.adapters.lerobot.rebot.record_trial:make_session',
            options=dict(calibration_run=source,episode_seconds=args.seconds,output_dir=str(folder/'control'))),
        input_backend='terminal',policy_sync_to_teleop=True,policy_sync_parallel=False,
        intervention_state_machine_enabled=True,intervention_toggle_key=' ',
        rlt=RLTRecordConfig(enable=False,online_replay=False,start_in_teleop=False),
        vla_ref=False,require_episode_success_label=False,enable_episode_outcome_labeling=True,
        default_episode_success=None,play_sounds=False,communication_retry_timeout_s=0)
    configure_logging(folder/'record.log','INFO')
    print('空载切换：SPACE接管（等待“接管就绪”再拖动）；脱手后SPACE交回；s/f结束并标记本轮切换结果。',flush=True)
    try:record(cfg)
    except BaseException as exc:
        (folder/'failure.json').write_text(json.dumps(dict(phase='native_recording',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()),indent=2))
        raise
    print('短录制已结束，数据和控制日志：'+str(folder),flush=True)
    return 0
