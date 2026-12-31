"""Human takeover uses measured targets and continuous model support; fake motors only."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace as NS
import numpy as np
import pytest
from evo_rlt.adapters.lerobot.rebot import dual_control,leader
from tests.rebot.test_native_manual import native_plant
from tests.rebot.test_leader import parameters,history


@pytest.mark.parametrize('candidate',[False,True])
def test_manual_entry_ignores_old_policy_anchor_and_keeps_model_support(monkeypatch,candidate):
    clock=[1.];now=NS(monotonic=lambda:clock[0])
    monkeypatch.setattr(dual_control,'time',now);monkeypatch.setattr(leader,'time',now)
    robot,state,_=native_plant();original=deepcopy(vars(robot.config))
    trial=parameters()
    if candidate:trial.update(manual_kp=[15.]*6,damping=[2.5]*6+[1.5],gravity_scale=[1.,.98,.98,1.,1.,1.])
    else:trial['manual_kp']=[0.]*6
    seen=[]
    def gravity(q):seen.append(q.copy());return np.full(6,.5+.01*q[1])
    rt=leader.LeaderRuntime(robot,'leader',trial=trial,gravity=gravity)
    measured=np.array([.2,.5,.6,.2,.2,.2,0.]);state['physical'][:]=measured
    rt.target=measured+np.array([.5,.5,.5,.5,.5,.5,0.])
    history(rt,clock)
    rt.prepare(epoch=1,physical=[0.]*7,mode='manual')
    assert not state['calls']
    clock[0]+=.001;rt.commit(epoch=1)
    for axis,(_,packet) in enumerate(state['calls'][-7:-1]):
        assert packet[0]==pytest.approx(np.deg2rad(measured[axis]))
        assert packet[4]==pytest.approx(0.,abs=1e-5)
    np.testing.assert_allclose(rt.entry_target,measured)
    assert not rt.ready_announced
    # Continue hand movement halfway through the gain fade. Neither the old
    # policy target nor the rate-limited follower target may become a spring.
    for step in range(1,51):
        clock[0]+=.02;state['physical'][1]=measured[1]+.05*step/50;rt.tick()
    packet=state['calls'][-6][1]
    assert packet[0]==pytest.approx(np.deg2rad(state['physical'][1]))
    assert 0<rt.candidate_alpha<1
    assert packet[4]==pytest.approx(rt.candidate_alpha*(.5+.01*state['physical'][1])*
                                    trial.get('gravity_scale',[1.]*6)[1])
    for _ in range(55):clock[0]+=.02;rt.tick()
    assert rt.ready_announced
    packet=state['calls'][-6][1]
    assert packet[2]==trial['manual_kp'][1]
    assert packet[3]==trial['damping'][1]
    assert np.array_equal(seen[-1],state['physical'])
    assert vars(robot.config)==original
    clock[0]+=.02;rt.prepare(epoch=2,physical=state['physical'],mode='position')
    clock[0]+=.001;rt.commit(epoch=2)
    assert not rt.ready_announced and rt.release_started is not None
    for _ in range(110):clock[0]+=.02;rt.tick()
    assert rt.transition_started is None and rt.release_started is None
    assert vars(robot.config)==original


@pytest.mark.parametrize('field,value',[('manual_kp',[16.]*6),('gravity_scale',[1.21]*6),('transition_seconds',0.)])
def test_recording_plan_validates_actual_manual_gains_before_runtime(tmp_path,field,value):
    from evo_rlt.cli.rebot_plan import recording_plan
    root=Path(__file__).resolve().parents[2]
    if not (root / 'configs/hardware/dual_rebot_record.json').is_file():
        pytest.skip("lab-only dual_rebot_record.json absent")
    for rel in ['configs/hardware','assets/calibration']:
        shutil.copytree(root/rel,tmp_path/rel,dirs_exist_ok=True)
    setup=tmp_path/'configs/hardware/dual_rebot_record.json';cameras=json.loads(setup.read_text())['cameras']
    model=tmp_path/'assets/models/synthetic';model.mkdir(parents=True)
    inputs={'observation.state':dict(shape=[7])}
    inputs.update({'observation.images.'+c['alias']:dict(shape=[3,224,224]) for c in cameras})
    (model/'config.json').write_text(json.dumps(dict(type='pi05',input_features=inputs,output_features={'action':dict(shape=[7])})))
    (model/'model.safetensors').write_bytes(b'synthetic')
    profile=tmp_path/'configs/hardware/dual_rebot_manual_pending.json'
    data=json.loads(profile.read_text());data[field]=value;profile.write_text(json.dumps(data))
    args=NS(phase_mode='always_vla',policy_path=str(model),online_replay=False,only_critical=False,start_with_teleop=False,
            vla_path=None,rl_token_path=None,encoder_output_norm=False,setup_json=str(setup),zero_reference_sha256=None,
            manual_profile=str(profile),rtc=False,vla_ref=False)
    with pytest.raises(ValueError,match='Invalid manual'):
        recording_plan(args,tmp_path)
