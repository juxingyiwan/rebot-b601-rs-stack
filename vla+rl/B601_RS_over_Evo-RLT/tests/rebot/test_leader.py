"""Native manual mode orchestration, with isolated simulated motor owners."""
from copy import deepcopy
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import leader as mod, dual_control, manual
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS
from evo_rlt.adapters.lerobot.rebot.lifecycle import CommandRejected
from tests.rebot.test_control import plant


def parameters():
    return dict(damping=[3.,5.,5.,3.,4.,4.,1.5],feedforward_torque_caps_nm=[2.,9.,9.,3.5,2.,2.,1.])


def native_config(robot):
    robot.config.mit_kp=dict(zip(JOINTS[:6],mod.EXPECTED_KP))
    robot.config.mit_kd=dict(zip(JOINTS[:6],mod.EXPECTED_KD))
    robot.config.gravity_mit_kd=dict(zip(JOINTS[:6],parameters()['damping'][:6]))
    robot.config.gravity_compensation=False
    robot.config.gripper_mit_kp=12.;robot.config.gripper_mit_kd=.05
    robot.config.gripper_mit_torque_limit=3.5
    robot.mit_output_torque_limit=lambda *args:.1
    return robot


class FakeNativeSender:
    """Packet recorder only. Actual native functions are tested separately."""
    def __init__(self,robot): self.robot=robot;self.prepared=None;self.parameters=None;self.history=[]
    def reset(self):self.prepared=None
    @property
    def feedforward(self):return self.prepared[-1]
    def prepare(self,physical,*,kp,kd,gravity,gripper_kp,gripper_kd,gripper_feedforward_limit):
        tau=self.robot.mit_output_torque_limit(None,None)
        if tau is None: raise CommandRejected('Invalid native gripper')
        self.prepared=(physical,np.r_[kp,0.],np.r_[kd,1.5],list(gravity)+[0.])
        self.parameters=dict(physical=np.asarray(physical).copy(),kp=np.asarray(kp).copy(),
            kd=np.asarray(kd).copy(),gravity=np.asarray(gravity).copy(),
            gripper_kp=float(gripper_kp),gripper_kd=float(gripper_kd),
            gripper_feedforward_limit=float(gripper_feedforward_limit))
    def send(self):
        physical,kp,kd,tau=self.prepared
        self.history.append({k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in self.parameters.items()})
        for i,j in enumerate(JOINTS):
            self.robot.motors[j].send_mit(float(np.deg2rad(physical[i])),0.,float(kp[i]),float(kd[i]),float(tau[i]))


def simulated_runtime(robot,spec):
    if spec.role=='leader':
        return mod.LeaderRuntime(native_config(robot),spec.role,trial=parameters(),gravity=lambda q:np.zeros(6),sender_factory=FakeNativeSender)
    return dual_control.B601ArmRuntime(robot,spec.role)


def history(rt,clock):
    rt.snapshot()
    for _ in range(4):clock[0]+=.02;rt.snapshot()
    clock[0]+=.02


def test_native_gain_transition_preserves_position_configuration_and_returns_to_position(monkeypatch):
    clock=[1.];monkeypatch.setattr(dual_control,'time',NS(monotonic=lambda:clock[0]));monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0]))
    robot,state=plant();native_config(robot);before=deepcopy(vars(robot.config))
    rt=mod.LeaderRuntime(robot,'leader',trial=parameters(),gravity=lambda q:np.ones(6),sender_factory=FakeNativeSender)
    history(rt,clock);rt.prepare(epoch=1,physical=[0.]*7,mode='manual')
    assert not state['calls']
    clock[0]+=.001;rt.commit(epoch=1)
    assert [c[2] for _,c in state['calls'][:6]]==list(mod.EXPECTED_KP)
    assert [c[3] for _,c in state['calls'][:6]]==list(mod.EXPECTED_KD)
    assert all(0.<=c[4]<1e-5 for _,c in state['calls'][:6])
    assert not rt.ready_announced
    for _ in range(110):clock[0]+=.02;rt.tick()
    assert rt.ready_announced
    assert [c[2] for _,c in state['calls'][-7:-1]]==[0.]*6
    assert [c[3] for _,c in state['calls'][-7:-1]]==parameters()['damping'][:6]
    np.testing.assert_allclose(rt.sender.history[-1]['gravity'],np.ones(6))
    destination=np.array([20.,15.,25.,10.,-10.,5.,60.])
    for step in range(1,31):
        state['physical']=destination*step/30;clock[0]+=.02;rt.tick()
    assert vars(robot.config)==before
    clock[0]+=.001
    assert rt.snapshot()['software_total_torque_cap'] is False
    clock[0]+=.02;rt.prepare(epoch=2,physical=destination,mode='position');clock[0]+=.001;rt.commit(epoch=2)
    assert rt.mode=='position' and not rt.ready_announced and rt.release_started is not None
    clock[0]+=.001
    status=rt.snapshot();assert not status['position_ready'] and status['runtime_mode']=='follower_position_transition_out'
    first_release=rt.sender.history[-1]
    np.testing.assert_allclose(first_release['kp'],np.zeros(6),atol=.01)
    np.testing.assert_allclose(first_release['gravity'],np.ones(6),atol=.01)
    for _ in range(110):clock[0]+=.02;rt.tick()
    assert rt.release_started is None and rt.transition_started is None
    final_release=rt.sender.history[-1]
    np.testing.assert_allclose(final_release['kp'],mod.EXPECTED_KP)
    np.testing.assert_allclose(final_release['kd'],mod.EXPECTED_KD)
    np.testing.assert_allclose(final_release['gravity'],np.zeros(6))
    clock[0]+=.001
    status=rt.snapshot();assert status['position_ready'] and status['runtime_mode']=='follower_position'
    assert state['calls'][-1][0]=='position'
    rt.after_reset();assert not rt.encoder_samples and rt.encoder_velocity is None


@pytest.mark.parametrize('failure',['margin','speed','gripper','gains','damping','transition_motion','transition_unsettled','history','clock'])
def test_faults_reject_before_any_native_motor_send(monkeypatch,failure):
    clock=[1.];monkeypatch.setattr(dual_control,'time',NS(monotonic=lambda:clock[0]));monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0]))
    robot,state=plant();native_config(robot)
    if failure in ('gains','damping'):
        table=robot.config.mit_kp if failure=='gains' else robot.config.gravity_mit_kd
        table[JOINTS[1]]=1.
        with pytest.raises(CommandRejected):mod.LeaderRuntime(robot,'leader',trial=parameters(),gravity=lambda q:np.zeros(6),sender_factory=FakeNativeSender)
        return
    rt=mod.LeaderRuntime(robot,'leader',trial=parameters(),gravity=lambda q:np.array([1.8 if failure=='margin' else 0.]+[0.]*5),sender_factory=FakeNativeSender)
    if failure=='history':rt.snapshot();clock[0]+=.01
    elif failure=='clock':rt.snapshot()
    else:history(rt,clock)
    if failure=='speed':state['physical'][0]=10.
    if failure=='transition_motion':
        rt.transition_started=clock[0]-.5;rt.entry_target=np.zeros(7);state['physical'][0]=6.
    if failure=='transition_unsettled':rt.transition_started=-1.;state['physical'][1]=1.
    if failure=='gripper':robot.mit_output_torque_limit=lambda *args:None
    with pytest.raises(CommandRejected):rt.prepare(epoch=1,physical=[0.]*7,mode='manual')
    assert not state['calls'] and rt.pending is None


def test_diagnostic_encoder_velocity_never_changes_feedforward_or_native_kd(monkeypatch):
    clock=[1.];monkeypatch.setattr(dual_control,'time',NS(monotonic=lambda:clock[0]));monkeypatch.setattr(mod,'time',NS(monotonic=lambda:clock[0]))
    robot,state=plant();native_config(robot)
    rt=mod.LeaderRuntime(robot,'leader',trial=parameters(),gravity=lambda q:np.ones(6),sender_factory=FakeNativeSender)
    rt.transition_started=-2.;rt.ready_announced=True;rt.mode='manual'
    history(rt,clock)
    rt.tick();first=state['calls'][-7:]
    state['physical'][0]=1.;clock[0]+=.02;rt.tick();second=state['calls'][-7:]
    assert rt.encoder_velocity[0]!=0.
    assert [c[4] for _,c in first]==[c[4] for _,c in second]
    assert [c[3] for _,c in first]==[c[3] for _,c in second]
    assert not hasattr(rt,'damping_velocity')


def test_model_replacement_rejected_before_any_hardware(tmp_path):
    model=tmp_path/'model.urdf';model.write_text('different model')
    with pytest.raises(ValueError,match='gravity model'):
        manual.verify_model(NS(gravity_urdf_path=model,gravity_compensation=False),{'urdf_sha256':'0'*64})


@pytest.mark.parametrize('change',['commissioned','caps','calibration','legacy_schema','backend'])
def test_trial_cannot_silently_expand_rebind_or_load_legacy_controller(tmp_path,monkeypatch,change):
    original=manual.registration('leader');data=manual.load_trial()
    if change=='commissioned':data['commissioned']=True
    elif change=='caps':data['feedforward_torque_caps_nm'][0]=3.
    elif change=='legacy_schema':data['schema']='evo-rlt.b601-supported-teleop-trial.v1'
    elif change=='backend':data['backend']='external_encoder_damping'
    else:data['calibration_sha256']='0'*64
    path=tmp_path/manual.PROFILE;path.parent.mkdir(parents=True);path.write_text(__import__('json').dumps(data))
    monkeypatch.setattr(manual,'registration',lambda *a,**kw:original)
    with pytest.raises(ValueError):manual.load_trial(tmp_path)
