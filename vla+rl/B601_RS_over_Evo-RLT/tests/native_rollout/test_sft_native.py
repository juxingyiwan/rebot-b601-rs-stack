"""Native LeRobot 0.6 CLI compatibility, without opening cameras or motors."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from threading import Event
import io
import sys
import numpy as np
import pytest

pytest.importorskip('lerobot.rollout')
from evo_rlt.adapters.lerobot import sft_rollout as mod
from evo_rlt.adapters.lerobot.rebot import native_policy_robot as native
from evo_rlt.adapters.lerobot.rebot import policy_position as position
from evo_rlt.adapters.lerobot.rebot.policy_frame import PolicyFrame
from evo_rlt.adapters.lerobot.rebot.dual_control import KEYS,physical_to_action,action_to_physical
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected,ThermalReturnRequired


def config():
    return NS(robot=NS(type='seeed_b601_rs_follower',port='can0',can_adapter='socketcan',cameras={},calibration_dir='assets/calibration'),
        strategy=NS(type='base',supports_interactive=True),inference=NS(type='sync'),teleop=None,
        duration=60.,return_to_initial_position=True,interactive=True,display_data=False,
        play_sounds=False,autosteer_interval_s=10.)


@pytest.mark.parametrize('owner,key,value',[
    ('robot','type','other'),('robot','port','can1'),('robot','can_adapter','serial'),
    ('strategy','type','dagger'),('inference','type','rtc'),(None,'teleop',object()),
    (None,'duration',0.),(None,'duration',61.),(None,'duration',float('nan')),
    (None,'return_to_initial_position',False)])
def test_bad_config_rejected_before_factory(owner,key,value):
    cfg=config();setattr(getattr(cfg,owner) if owner else cfg,key,value)
    with pytest.raises(ValueError):mod.validate_config(cfg)


def plant(monkeypatch):
    now=[1.];monkeypatch.setattr(native,'time',NS(monotonic=lambda:now[0]))
    monkeypatch.setattr(position,'time',NS(monotonic=lambda:now[0]))
    q=np.zeros(7);health={'temperature_max':25.};sent=[];events=[];calls=[]
    limits={k[:-4]:(-145.,270.) for k in KEYS}
    scope=NS(bind=lambda:None,last_target=None,last_changed=None,deadline=None)
    life=NS(ready=True,closed=False,failure=None,policy_blocked=False,
        feedback=lambda:NS(refresh_disabled=lambda:(q.copy(),health.copy())))
    def send(a):
        target=action_to_physical(a);q[:]=target;sent.append(target.copy())
        return dict(zip(KEYS,target.tolist())) # actual native driver's return units
    raw=NS(config=NS(joint_limits=limits),sft_home=life,_policy_trial=scope,
        cameras={'front':NS(async_read=lambda:np.zeros((480,640,3),dtype=np.uint8))},
        connect=lambda:calls.append('connect'),disconnect=lambda:calls.append('disconnect'),send_action=send)
    frame=PolicyFrame((2.,3.,4.,5.,6.,7.,8.))
    proxy=native.NativePolicyRobot(raw,lambda event,**kw:events.append((event,kw)),frame=frame)
    proxy.connect()
    return proxy,raw,q,health,sent,events,calls,now


def test_observations_and_actions_retain_training_zero_and_driver_scale(monkeypatch):
    proxy,raw,q,health,sent,events,calls,now=plant(monkeypatch)
    row=proxy.get_observation()
    np.testing.assert_allclose([row[k] for k in KEYS],proxy.frame.offset_deg)
    assert row['front'].shape==(480,640,3)
    proxy.begin_segment(60);now[0]+=.05
    desired=np.full(7,.25)
    result=proxy.send_action(proxy.frame.from_hardware_action(physical_to_action(desired)))
    np.testing.assert_allclose(sent[-1],desired)
    np.testing.assert_allclose(action_to_physical(result),desired+proxy.frame.offset_deg)
    np.testing.assert_allclose(events[-1][1]['hardware_target_deg'],desired)


def test_slew_clip_tracking_and_verified_home_anchor(monkeypatch):
    proxy,raw,q,health,sent,events,calls,now=plant(monkeypatch)
    now[0]+=.05
    action=proxy.frame.from_hardware_action(physical_to_action(np.full(7,500.)))
    proxy.send_action(action);np.testing.assert_allclose(sent[-1],.6)
    q[0]=20.
    with pytest.raises(CommandRejected,match='tracking'):proxy.send_action(action)
    assert len(sent)==1
    proxy.reset_command_anchor()
    np.testing.assert_array_equal(proxy.last_target,0.)


@pytest.mark.parametrize('method',['get_observation','send_action','check_health'])
def test_65c_stops_before_camera_or_action(monkeypatch,method):
    proxy,raw,q,health,sent,events,calls,now=plant(monkeypatch)
    health['temperature_max']=65.
    with pytest.raises(ThermalReturnRequired):
        getattr(proxy,method)({k:0. for k in KEYS}) if method=='send_action' else getattr(proxy,method)()
    assert not sent


def test_new_segment_gets_its_own_budget_after_long_idle(monkeypatch):
    proxy,raw,q,health,sent,events,calls,now=plant(monkeypatch)
    now[0]=1000.;proxy.begin_segment(60.)
    assert raw._policy_trial.deadline==1062.
    raw.sft_home.policy_blocked=True
    with pytest.raises(CommandRejected):proxy.begin_segment(60.)


@pytest.mark.parametrize('axis,measured,allowed',[(0,6.,False),(6,60.,True),(6,-20.,False),(6,280.,False)])
def test_tracking_allows_blocked_closing_without_losing_arm_guards(axis,measured,allowed):
    q=np.zeros(7);q[axis]=measured;bounds=np.array([[-1.,270.]]*7)
    if allowed:position.task_tracking(np.zeros(7),q,bounds)
    else:
        with pytest.raises(CommandRejected):position.task_tracking(np.zeros(7),q,bounds)


def test_real_native_factory_constructs_cameras_features_and_70c_guard_without_io():
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
    arm=registration('follower')
    cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port='can0',calibration_dir=arm['calibration'].parent,
        cameras={'front':OpenCVCameraConfig(index_or_path='/dev/video0',width=640,height=480,fps=30)})
    proxy=native.make_policy_robot(cfg,lambda *a,**kw:None)
    assert proxy.inner.bus is None and not proxy.cameras['front'].is_connected
    assert proxy.observation_features['front']==(480,640,3)
    assert set(proxy.action_features)==set(KEYS)
    assert proxy.inner._driver_limit_policy['temperature_limit_c']==70.
    proxy.inner._policy_trial.validate_config()


def test_actual_native_send_passes_scope_packet_checks_and_physical_return_units(monkeypatch):
    from lerobot_robot_seeed_b601 import SeeedB601RSFollower,SeeedB601RSFollowerConfig
    from evo_rlt.adapters.lerobot.rebot.registered_arm import registration
    from evo_rlt.adapters.lerobot.rebot.lifecycle import ReleaseGuard
    arm=registration('follower');cfg=SeeedB601RSFollowerConfig(id=arm['robot_id'],port='can0',calibration_dir=arm['calibration'].parent,cameras={})
    proxy=native.make_policy_robot(cfg,lambda *a,**kw:None);robot=proxy.inner;packets=[]
    monkeypatch.setattr(SeeedB601RSFollower,'is_connected',property(lambda self:True))
    robot._check_motor_temperatures=lambda *a,**kw:None
    robot.mit_output_torque_limit=lambda motor,pos:1.
    robot.sft_home.ready=True
    robot.motors={name:ReleaseGuard(NS(get_state=lambda:NS(pos=0.,vel=0.),
        send_mit=lambda *args,n=name:packets.append((n,args))),robot.sft_home,name) for name in robot.motor_names}
    now=[1.];monkeypatch.setattr(native,'time',NS(monotonic=lambda:now[0]));monkeypatch.setattr(position,'time',NS(monotonic=lambda:now[0]))
    robot._policy_trial.bind();proxy.reset_command_anchor();now[0]+=.05
    robot.sft_home.feedback=lambda:NS(refresh_disabled=lambda:(np.zeros(7),dict(temperature_max=25.)))
    target=np.full(7,.25)
    proxy.send_action(proxy.frame.from_hardware_action(physical_to_action(target)))
    assert len(packets)==7 and packets[-1][1]==(0,0,0,1.5,1.)
    np.testing.assert_allclose(proxy.last_target,target)


def context():
    cfg=config();parent=Event();event=mod.LinkedEvent(parent);calls=[]
    life=NS(monitor=NS(shutdown_only=False),home=lambda reason:calls.append('home:'+reason) or True,
        block_policy=lambda:calls.append('block'))
    robot=NS(sft_home=life,begin_segment=lambda d:calls.append('begin'),
        reset_command_anchor=lambda:calls.append('anchor'),disconnect=lambda:calls.append('disconnect'),
        check_health=lambda:calls.append('health'))
    engine=NS(task='task',failed=False,failure_traceback=None,
        set_answer_observer=lambda cb:None,pause=lambda:calls.append('pause'),stop=lambda:calls.append('engine-stop'),
        pump_query=lambda:None,stop_autosteer=lambda:None,drop_pending_query=lambda:None,
        drop_ready_subtask_answers=lambda:None,set_task=lambda task:False)
    ctx=NS(runtime=NS(cfg=cfg,shutdown_event=event),hardware=NS(robot_wrapper=NS(inner=robot),initial_position={'q':0}),policy=NS(inference=engine))
    return ctx,robot,engine,calls


def test_strategy_duration_reset_and_teardown_keep_native_home_order(monkeypatch):
    ctx,robot,engine,calls=context();strategy=mod.SFTStrategy(ctx.runtime.cfg.strategy);strategy._engine=engine
    monkeypatch.setattr(mod.BaseStrategy,'run',lambda self,ctx:calls.append('native-run'))
    strategy.run(ctx);strategy.return_to_initial_position(ctx.hardware);strategy.teardown(ctx)
    assert calls==['begin','native-run','pause','home:duration','anchor','home:reset','anchor','block','disconnect','engine-stop']


def test_running_thermal_return_stops_global_interactive_session(monkeypatch):
    ctx,robot,engine,calls=context();strategy=mod.SFTStrategy(ctx.runtime.cfg.strategy);strategy._engine=engine
    def hot(*args):raise ThermalReturnRequired('65C')
    monkeypatch.setattr(mod.BaseStrategy,'run',hot)
    strategy.run(ctx)
    assert ctx.runtime.shutdown_event.parent.is_set() and calls==['begin','pause','disconnect']


def test_idle_thermal_return_uses_motor_owner_then_ends_session():
    ctx,robot,engine,calls=context()
    def hot():raise ThermalReturnRequired('65C')
    robot.check_health=hot
    controller=mod.SFTController(NS(config=ctx.runtime.cfg.strategy),ctx);controller.serve()
    assert calls==['pause','disconnect'] and controller.stopped
    assert ctx.runtime.shutdown_event.parent.is_set()


def test_native_controller_start_reset_repeat_stop_are_restartable():
    ctx,robot,engine,calls=context();events=[]
    strategy=NS(config=ctx.runtime.cfg.strategy,reset_control_state=lambda:calls.append('reset-control'),
        run=lambda ctx:calls.append('run'),return_to_initial_position=lambda hw:calls.append('home') or True)
    controller=None;segments=[0]
    def on_event(event,payload):
        events.append(event)
        if event is mod.RolloutEvent.SEGMENT_ENDED:
            segments[0]+=1
            if segments[0]==1:controller.reset()
            else:controller.stop()
        elif event is mod.RolloutEvent.RESET_DONE:controller.start()
    controller=mod.SFTController(strategy,ctx,on_event=on_event)
    controller.start();controller.serve()
    assert calls.count('run')==2 and calls.count('home')==1
    assert events[-1] is mod.RolloutEvent.STOPPED
    assert not controller.start()


@pytest.mark.parametrize('line',['start','/start','reset','/reset','stop','/stop'])
def test_original_terminal_commands_remain_supported(line,monkeypatch):
    ctx,robot,engine,calls=context();session=mod.SFTSession(NS(config=ctx.runtime.cfg.strategy),ctx,input_stream=io.StringIO())
    command=line.strip('/');monkeypatch.setattr(session.controller,command,lambda:calls.append(command))
    session._handle_line(line)
    assert command in calls


def test_original_lerobot_cli_parses_and_reaches_restored_adapter(monkeypatch):
    import os
    from pathlib import Path
    from lerobot.scripts import lerobot_rollout
    captured=[]
    def accept(cfg):
        mod.validate_config(cfg);captured.append(cfg)
    root=Path(mod.PROJECT_ROOT)
    args=['lerobot-rollout','--strategy.type=base','--inference.type=sync',
        '--policy.path='+os.environ.get('EVO_RLT_PI05_CHECKPOINT', '<PATH_TO_CHECKPOINT>'),
        '--policy.device=cuda','--policy.dtype=bfloat16','--robot.type=seeed_b601_rs_follower',
        '--robot.id=follower1','--robot.port=can0','--robot.can_adapter=socketcan',
        '--robot.calibration_dir='+str(root/'assets/calibration/b601_rs_rebot102/follower1'),
        '--robot.cameras={"front":{"type":"opencv","index_or_path":"/dev/video0","width":640,"height":480,"fps":30,"fourcc":"MJPG"},"side":{"type":"opencv","index_or_path":"/dev/video1","width":640,"height":480,"fps":30,"fourcc":"MJPG"}}',
        '--task=Grasp the cube to the bowl','--device=cuda','--fps=30','--duration=60',
        '--interactive=true','--display_data=true','--play_sounds=false']
    monkeypatch.setattr(sys,'argv',args);monkeypatch.setattr(mod,'run',accept)
    lerobot_rollout.main()
    assert len(captured)==1 and set(captured[0].robot.cameras)=={'front','side'}


def test_documented_bash_command_parses_unchanged_in_original_cli(monkeypatch):
    import subprocess
    from lerobot.scripts import lerobot_rollout
    doc_path = mod.PROJECT_ROOT/'docs/cube2box.md'
    if not doc_path.is_file():
        pytest.skip("lab-only docs/cube2box.md absent")
    text=doc_path.read_text()
    section=text.split('### 实验机检验 SFT',1)[1]
    command=section.split('```bash',1)[1].split('```',1)[0].strip()
    assert '\\\n' not in command and 'conda activate lerobot' in command
    subprocess.run(['bash','-n'],input=command,text=True,check=True)
    command=command.replace('lerobot-rollout "${pi05_args[@]}"',"printf '%s\\0' \"${pi05_args[@]}\"")
    result=subprocess.run(['bash'],input=command.encode(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    args=[v.decode() for v in result.stdout.split(b'\0') if v]
    captured=[];monkeypatch.setattr(sys,'argv',['lerobot-rollout',*args]);monkeypatch.setattr(mod,'run',captured.append)
    lerobot_rollout.main()
    cfg=captured[0];mod.validate_config(cfg)
    assert cfg.task=='Grasp the cube to the bowl' and cfg.fps==30
    assert cfg.policy.dtype=='bfloat16' and len(cfg.robot.cameras)==2


@pytest.mark.parametrize('fail_at',[None,'model','setup'])
def test_run_prehome_disables_before_model_and_errors_clean_up(tmp_path,monkeypatch,fail_at):
    from lerobot.rollout import context as native_context
    calls=[];cfg=config();cfg.interactive=False
    monkeypatch.setattr(mod,'PROJECT_ROOT',tmp_path)
    monkeypatch.setattr(mod,'control_locks',lambda path:nullcontext())
    monkeypatch.setattr(mod,'require_hardware_available',lambda op:None)
    def factory(config,journal,**kwargs):
        role='prehome' if kwargs.get('startup_reason')=='pre_experiment' else 'experiment'
        return NS(connect=lambda:calls.append(role+':connect'),disconnect=lambda:calls.append(role+':disconnect'))
    monkeypatch.setattr(mod,'make_follower',factory);monkeypatch.setattr(mod,'make_policy_robot',factory)
    def build(config,event):
        calls.append('model')
        if fail_at=='model':raise RuntimeError('model failure')
        robot=native_context.make_robot_from_config(config.robot);robot.connect()
        return NS(hardware=NS(robot_wrapper=NS(inner=robot)))
    monkeypatch.setattr(native_context,'build_rollout_context',build)
    class Strategy:
        def __init__(self,config):pass
        def setup(self,ctx):
            calls.append('setup')
            if fail_at=='setup':raise RuntimeError('setup failure')
        def run(self,ctx):calls.append('run')
        def teardown(self,ctx):calls.append('teardown')
    monkeypatch.setattr(mod,'SFTStrategy',Strategy)
    if fail_at:
        with pytest.raises(RuntimeError,match=fail_at):mod.run(cfg)
    else:mod.run(cfg)
    assert calls[:3]==['prehome:connect','prehome:disconnect','model']
    if fail_at!='model':assert 'experiment:disconnect' in calls and 'teardown' in calls
    assert calls.count('prehome:disconnect')==2 # native cleanup is idempotent
