"""No-gravity supported operation: actual native packets, no hardware I/O."""
import math
import io
from types import SimpleNamespace as NS,MethodType

import numpy as np
import pytest

from evo_rlt.adapters.lerobot.rebot import supported_teleop as mod
from evo_rlt.adapters.lerobot.rebot.dual_control import physical_to_action
from evo_rlt.adapters.lerobot.rebot.lifecycle import HomingLifecycle,ReleaseGuard,CommandRejected,probe_scope
from evo_rlt.adapters.lerobot.rebot.position_probe import KP,KD
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS


def test_parked_native_home_residual_is_accepted_by_two_degree_probe_checks(monkeypatch):
    from evo_rlt.adapters.lerobot.rebot.position_probe import sample_check, preflight_pose
    measured=[.714122,.076905,-.010986,-.164797,-1.439231,.054932,-.076905]
    assert np.array_equal(mod.check_startup_pose(measured),measured)
    for role in ('leader','follower'):
        robot,_=scoped(monkeypatch,role)
        assert np.array_equal(robot._supported_teleop.check_startup_pose(measured),measured)
    sample_check(measured,[0.]*7)
    reports={r:dict(blockers=[],samples=[{i:dict(position_deg=q,mode=0,flags=0)
        for i,q in enumerate(measured,1)}]) for r in ('leader','follower')}
    preflight_pose(reports,check_pose=mod.check_startup_pose)
    preflight_pose(reports)
    reports['leader']['samples'][-1][1]['mode']=2
    with pytest.raises(CommandRejected,match='disabled'):preflight_pose(reports,check_pose=mod.check_startup_pose)


@pytest.mark.parametrize('index,value',[(0,2.001),(1,-2.001),(4,-3.001),(6,.501),(6,-.501),(0,float('nan'))])
def test_supported_startup_still_rejects_unparked_or_nonfinite_feedback(index,value):
    q=[0.]*7;q[index]=value
    with pytest.raises(CommandRejected):mod.check_startup_pose(q)


def scoped(monkeypatch,role='leader',bind=True):
    from tests.rebot.test_native_manual import native_plant
    from lerobot_robot_seeed_b601 import SeeedB601RSFollower
    robot,state,_=native_plant()
    robot._in_safe_zero=False
    robot.mit_output_torque_limit=MethodType(SeeedB601RSFollower.mit_output_torque_limit,robot)
    robot._position_probe=None
    monkeypatch.setattr(mod,'load_profile',lambda *a,**k:{})
    robot.sft_home=HomingLifecycle(robot,lambda *a,**k:None,
        monitor_factory=lambda *a,**k:NS(refresh_disabled=lambda:(state['physical'].copy(),{'temperature_max':25.})))
    robot.sft_home.ready=True
    robot.motors={j:ReleaseGuard(m,robot.sft_home,j) for j,m in robot.motors.items()}
    robot._supported_teleop=mod.SupportedTeleopScope(robot,role)
    if bind:robot._supported_teleop.bind(30)
    robot.send_action=lambda a:robot.sft_home.send(lambda b:SeeedB601RSFollower.send_action(robot,b),a)
    return robot,state


def test_native_fade_reaches_drag_mode_with_exactly_zero_arm_feedforward(monkeypatch):
    now=[100.]
    def clock():now[0]+=.0001;return now[0]
    monkeypatch.setattr(mod.time,'monotonic',clock)
    robot,state=scoped(monkeypatch,bind=False)
    runtime=mod.runtime_factory(robot,NS(role='leader',options={'seconds':30}))
    runtime.snapshot();now[0]+=.1;runtime.snapshot()
    runtime.prepare(epoch=1,physical=[0.]*7,mode='manual');runtime.commit(epoch=1)
    for _ in range(52):now[0]+=.05;runtime.tick()
    assert runtime.ready_announced and runtime.mode=='manual'
    packets=[(j,a) for j,a in state['calls'] if j in JOINTS[:6]]
    assert len(packets)>=18 and all(a[4]==0. for j,a in packets)
    for i,(j,a) in enumerate(packets[-6:]):
        assert a[2]==KP[i] and a[3]==KD[i]
    state['physical'][0]=.4;now[0]+=.05;runtime.tick()
    assert runtime.pose_hold.state=='FOLLOW'
    for i,(_,a) in enumerate(state['calls'][-7:-1]):
        assert a[2]==mod.MANUAL_KP[i] and a[3]==mod.MANUAL_KD[i]
    for _ in range(14):now[0]+=.05;runtime.tick()
    assert runtime.pose_hold.state=='HOLD'
    for i,(_,a) in enumerate(state['calls'][-7:-1]):assert a[2:]==(KP[i],KD[i],0.)
    assert robot.config.gravity_compensation is False
    assert tuple(robot.config.mit_kp[j] for j in JOINTS[:6])==KP
    runtime.after_reset();runtime.tick()
    assert runtime.mode=='position'
    for i,(_,a) in enumerate(state['calls'][-7:-1]):assert a[2:]==(KP[i],KD[i],0.)


def test_nonzero_gravity_and_wrong_damping_reject_before_native_packets(monkeypatch):
    robot,state=scoped(monkeypatch)
    from evo_rlt.adapters.lerobot.rebot.native_manual import NativeManualSender
    sender=NativeManualSender(robot)
    args=dict(kp=list(mod.MANUAL_KP),kd=list(mod.MANUAL_KD),gravity=[0.]*6,
              gripper_kp=0.,gripper_kd=0.,gripper_feedforward_limit=1.)
    for change in [dict(gravity=[.001,0,0,0,0,0]),dict(kd=[1.]*6),dict(kp=[0.,1.,0.,0.,0.,0.])]:
        with pytest.raises(CommandRejected):sender.prepare([0.]*7,**dict(args,**change))
    assert state['calls']==[]
    sender.prepare([0.]*7,**args);sender.send()
    assert len(state['calls'])==7


def test_follower_keeps_native_stiffness_and_accepts_original_joint_range(monkeypatch):
    robot,state=scoped(monkeypatch,'follower');runtime=mod.SupportedFollowerRuntime(robot,'follower')
    state['physical'][:]=[4.,6.,8.,2.,3.,4.,12.]
    runtime.prepare(epoch=1,physical=state['physical'].tolist(),mode='position');runtime.commit(epoch=1)
    assert len(state['calls'])==7
    for i,(_,a) in enumerate(state['calls'][:6]):assert a==(pytest.approx(math.radians(state['physical'][i])),0.,KP[i],KD[i],0.)
    with pytest.raises(CommandRejected):robot.motors[JOINTS[0]].send_mit(0,0,0,3,0)
    with pytest.raises(CommandRejected):runtime.prepare(epoch=2,physical=[0.]*7,mode='manual')


def test_scope_never_escapes_to_other_probes_or_register_writes(monkeypatch):
    robot,state=scoped(monkeypatch)
    assert probe_scope(robot) is robot._supported_teleop
    robot._position_probe=object()
    with pytest.raises(CommandRejected):probe_scope(robot)
    robot._position_probe=None
    motor=ReleaseGuard(NS(robstride_set_param_f32=lambda *a:pytest.fail('register changed')),robot.sft_home,JOINTS[0])
    with pytest.raises(CommandRejected):motor.robstride_set_param_f32(0x700b,1.)
    robot._supported_teleop.deadline=0
    with pytest.raises(CommandRejected):robot._supported_teleop.position([0.]*7)
    assert not state['calls']


def test_cli_refuses_missing_support_and_unbounded_background_before_motor_factory(capsys):
    from evo_rlt.cli.rebot import main
    assert main(['teleop-supported'])==0
    assert '"gravity_feedforward": false' in capsys.readouterr().out
    for args in [['--execute'],['--seconds','121'],['--execute','--load-bearing-support','--noninteractive']]:
        with pytest.raises(SystemExit):main(['teleop-supported',*args])


def test_stationary_or_unresponsive_follower_cannot_approve_teleoperation_motion():
    rows=[dict(physical_deg={'leader':[float(x),0,0,0,0,0,0],
                             'follower':[float(x)-.1,0,0,0,0,0,0]}) for x in np.linspace(0,2,50)]
    assert mod.motion_result(rows)['verified']
    for r in rows:r['physical_deg']['follower']=[0.]*7
    assert not mod.motion_result(rows)['verified']
    assert not mod.motion_result([])['verified']


def test_missing_terminal_never_queries_hardware(monkeypatch,tmp_path):
    from evo_rlt.adapters.lerobot.rebot import maintenance
    calls=[]
    monkeypatch.setattr(mod,'load_profile',lambda:{})
    monkeypatch.setattr(mod.sys,'stdin',io.StringIO())
    monkeypatch.setattr(maintenance,'preflight',lambda:calls.append('hardware'))
    result=mod.execute(tmp_path/'no_terminal')
    assert not calls and not result['passed'] and 'terminal' in result['error']


def test_only_explicit_background_smoke_accepts_a_stationary_loop(monkeypatch,capsys):
    from evo_rlt.cli.rebot import main
    monkeypatch.setattr(mod,'execute',lambda *a,**k:dict(loop_and_shutdown_passed=True,passed=False))
    common=['teleop-supported','--execute','--load-bearing-support','--seconds','5']
    assert main(common+['--noninteractive'])==0
    assert main(common)==1


def test_hold_evidence_requires_both_entry_and_after_drag_with_bounded_error():
    rows=[]
    for source,start in [('captured_on_entry',0.),('captured_after_quiet',4.)]:
        rows += [dict(elapsed_s=start+i*.06,leader_pose_state='HOLD',leader_target_source=source,
            physical_deg={'leader':[0.]*7},leader_hold_target_deg=[0.]*7) for i in range(40)]
    assert not mod.hold_result(rows)['passed']  # quiet recapture without real movement is not post-drag evidence
    movement=[dict(elapsed_s=2.5+i*.1,leader_pose_state='FOLLOW',physical_deg={'leader':[0.,float(i),0.,0.,0.,0.,0.]}) for i in range(4)]
    rows=rows[:40]+movement+rows[40:]
    assert mod.hold_result(rows)['passed']
    assert not mod.hold_result(rows[:40])['passed']
    rows[-1]['physical_deg']['leader'][1]=2.01
    assert not mod.hold_result(rows)['passed']


def test_parked_wrist_offset_admission_does_not_relax_home_or_motion_tracking():
    from evo_rlt.adapters.lerobot.rebot.native_homing import ARM_TOLERANCE_DEG
    from evo_rlt.adapters.lerobot.rebot.position_probe import TRACKING_ERROR_DEG,sample_check
    q=np.zeros(7);q[4]=-2.64774548;mod.check_startup_pose(q)
    with pytest.raises(CommandRejected):sample_check(q,np.zeros(7))
    q[4]=-3.001
    with pytest.raises(CommandRejected):mod.check_startup_pose(q)
    assert ARM_TOLERANCE_DEG==2. and TRACKING_ERROR_DEG==(2.,)*6


def hold_evidence():
    def held(source,start):
        return [dict(elapsed_s=start+i*.06,leader_pose_state='HOLD',leader_target_source=source,
            physical_deg={'leader':[0.]*7},leader_hold_target_deg=[0.]*7) for i in range(40)]
    movement=[dict(elapsed_s=2.5+i*.1,leader_pose_state='FOLLOW',physical_deg={'leader':[0.,float(i),0.,0.,0.,0.,0.]}) for i in range(4)]
    return held('captured_on_entry',0.)+movement+held('captured_after_quiet',4.)


def test_target_error_within_five_degrees_cannot_hide_continuous_drift():
    rows=hold_evidence()
    for i,r in enumerate(rows[-40:]):r['physical_deg']['leader'][1]=i*.03
    report=mod.hold_result(rows)
    assert report['after_drag']['max_abs_error_deg']<2.
    assert not report['after_drag']['passed']


def test_stationary_hold_uses_temporary_five_degree_result_tolerance():
    rows=hold_evidence()
    for r in rows:
        if r.get('leader_pose_state')=='HOLD':r['physical_deg']['leader'][2]=4.99
    report=mod.hold_result(rows)
    assert report['passed'] and report['entry']['tolerance_deg']==5.
    for r in rows:
        if r.get('leader_pose_state')=='HOLD':r['physical_deg']['leader'][2]=5.01
    assert not mod.hold_result(rows)['passed']


def test_a_moving_hold_target_is_not_stationarity_evidence():
    rows=hold_evidence()
    for i,r in enumerate(rows[-40:]):
        r['physical_deg']['leader'][1]=i*.02;r['leader_hold_target_deg'][1]=i*.02
    assert not mod.hold_result(rows)['passed']


def test_an_earlier_hold_cannot_approve_an_unheld_later_drag():
    rows=hold_evidence()
    rows += [dict(elapsed_s=7.+i*.1,leader_pose_state='FOLLOW',physical_deg={'leader':[0.,float(i),0.,0.,0.,0.,0.]}) for i in range(4)]
    assert not mod.hold_result(rows)['passed']
