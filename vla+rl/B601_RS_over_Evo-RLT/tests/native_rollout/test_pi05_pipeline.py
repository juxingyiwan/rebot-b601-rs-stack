"""Opt-in real checkpoint smoke; motor/camera device access is denied first."""
import os
from pathlib import Path
import pytest

pytestmark=pytest.mark.skipif(os.environ.get('EVO_NATIVE_PI05_SMOKE')!='1',
    reason='Opt-in 9 GB checkpoint/CUDA verification')


def test_real_pi05_native_rollout_on_simulated_hardware(monkeypatch):
    import sys,json,time,runpy
    from types import SimpleNamespace as NS
    from threading import Event
    import numpy as np
    root=Path(__file__).resolve().parents[2]
    isolation=runpy.run_path(str(root/'src/evo_rlt/cli/rebot_verify.py'))['install']()
    import torch
    # Leave the user's other CUDA processes alone; fail rather than overcommit.
    torch.cuda.set_per_process_memory_fraction(.5)
    from lerobot.scripts import lerobot_rollout
    from lerobot.rollout import context,LinkedEvent
    from evo_rlt.adapters.lerobot import sft_rollout as mod
    from evo_rlt.adapters.lerobot.rebot import native_policy_robot as native
    from evo_rlt.adapters.lerobot.rebot.dual_control import KEYS,action_to_physical
    checkpoint=Path(os.environ.get('EVO_RLT_PI05_CHECKPOINT', '<PATH_TO_CHECKPOINT>'))
    cameras={name:dict(type='opencv',index_or_path='/dev/video'+str(i),width=640,height=480,fps=30,fourcc='MJPG') for i,name in enumerate(['front','side'])}
    argv=['lerobot-rollout','--strategy.type=base','--inference.type=sync',
        '--policy.path='+str(checkpoint),'--policy.device=cuda','--policy.dtype=bfloat16',
        '--robot.type=seeed_b601_rs_follower','--robot.id=follower1','--robot.port=can0',
        '--robot.can_adapter=socketcan','--robot.calibration_dir='+str(root/'assets/calibration/b601_rs_rebot102/follower1'),
        '--robot.cameras='+json.dumps(cameras),'--task=Grasp the cube to the bowl',
        '--device=cuda','--fps=30','--duration=60','--interactive=true','--display_data=false','--play_sounds=false']
    captured=[]
    with monkeypatch.context() as m:
        m.setattr(sys,'argv',argv);m.setattr(mod,'run',captured.append)
        lerobot_rollout.main()
    cfg=captured[0];mod.validate_config(cfg)
    event=LinkedEvent(Event());q=np.zeros(7);actions=[];rows=[];calls=[]
    def factory(config):
        proxy=native.make_policy_robot(config,lambda kind,**kw:rows.append(dict(event=kind,**kw)))
        robot=proxy.inner
        robot.cameras={name:NS(connect=lambda:None,disconnect=lambda:None,is_connected=True,
            async_read=lambda:np.zeros((480,640,3),dtype=np.uint8)) for name in cameras}
        robot.sft_home.feedback=lambda:NS(refresh_disabled=lambda:(q.copy(),dict(temperature_max=25.)))
        robot.connect=lambda:setattr(robot.sft_home,'ready',True)
        def home(reason):q[:]=0.;calls.append('simulated-home:'+reason);return True
        robot.sft_home.home=home
        robot.disconnect=lambda:calls.append('simulated-disconnect')
        def send(action):
            target=action_to_physical(action);q[:]=target;actions.append(target.tolist())
            if len(actions)>=3:event.parent.set()
            return dict(zip(KEYS,target.tolist()))
        robot.send_action=send
        return proxy
    monkeypatch.setattr(context,'make_robot_from_config',factory)
    started=time.monotonic();ctx=context.build_rollout_context(cfg,event)
    strategy=mod.SFTStrategy(cfg.strategy)
    try:
        strategy.setup(ctx);strategy.run(ctx)
        assert not ctx.policy.inference.failed,ctx.policy.inference.failure_traceback
        assert len(actions)>=3 and rows
        assert np.isfinite(np.asarray(actions)).all()
        assert ctx.data.ordered_action_keys==list(KEYS)
    finally:strategy.teardown(ctx)
    result=dict(status='passed',hardware_access='DENIED',simulated_hardware=True,isolation=isolation,
        checkpoint=str(checkpoint),environment=sys.executable,policy_class=type(ctx.policy.policy).__name__,
        action_frames=len(actions),native_policy_events=rows,cleanup=calls,
        elapsed_s=time.monotonic()-started,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        policy_frame=ctx.hardware.robot_wrapper.inner.frame.summary())
    output=Path(os.environ['EVO_NATIVE_PI05_SMOKE_OUTPUT']);output.mkdir(parents=True,exist_ok=True)
    (output/'model_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
    print('REAL_PI05_NATIVE_SMOKE '+str(output),flush=True)
