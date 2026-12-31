import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from evo_rlt.adapters.lerobot.rebot.policy_frame import PolicyFrame, load_policy_frame
from evo_rlt.adapters.lerobot.rebot.dual_control import KEYS, SCALE, physical_to_action, action_to_physical
from tests.rebot.test_session import pair  # noqa: F401

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture
def registry(tmp_path):
    missing = [rel for rel in ['configs/hardware', 'assets/calibration'] if not (ROOT / rel).exists()]
    if missing:
        pytest.skip(f"lab-only hardware registry dirs absent: {missing}")
    for rel in ['configs/hardware','assets/calibration']:
        shutil.copytree(ROOT/rel,tmp_path/rel,dirs_exist_ok=True)
    return tmp_path


def test_actual_zero_record_preserves_asymmetric_observation_action_units():
    if not (ROOT / 'configs/hardware/dual_rebot_identity.json').is_file():
        pytest.skip("lab-only dual_rebot_identity.json absent")
    frame=load_policy_frame(ROOT)
    old=np.array(frame.offset_deg)
    np.testing.assert_allclose(frame.observation([0.]*7),old)
    new=physical_to_action([20.,10.,30.,-10.,5.,8.,90.])
    canonical=frame.from_hardware_action(new)
    np.testing.assert_allclose(action_to_physical(canonical),action_to_physical(new)+old)
    np.testing.assert_allclose(list(frame.to_hardware_action(canonical).values()),list(new.values()))
    assert frame.summary()['state_dim']==frame.summary()['action_dim']==7
    assert abs(old[-1])>6.
    assert canonical[KEYS[-1]]==pytest.approx((90.+old[-1])/6.)


@pytest.mark.parametrize('fault',['uid','nan','partial','path','missing_role'])
def test_bad_or_foreign_zero_record_fails_before_any_driver(registry,fault):
    f=registry/'assets/calibration/dual_rebot/current_zero_20261119.json'
    d=json.loads(f.read_text())
    if fault=='uid':d['result']['health_after']['leader']['identity_rounds']['1']=[['bad'],['bad']]
    if fault=='nan':d['registers_before']['follower']['1']['mechPos']=float('nan')
    if fault=='partial':d['motor_zero_write_count']=13
    if fault=='path':
        cfg=registry/'configs/hardware/dual_rebot_identity.json';v=json.loads(cfg.read_text())
        for role in v['roles']:v['roles'][role]['zero_reference']='../../../../outside.json'
        cfg.write_text(json.dumps(v))
    if fault=='missing_role':d['result']['health_after'].pop('leader')
    f.write_text(json.dumps(d))
    with pytest.raises((ValueError,RuntimeError,KeyError)):load_policy_frame(registry)


def test_mapped_observation_and_executed_manual_actions_enter_real_replay(pair,tmp_path):
    from evo_rlt.adapters.lerobot.record.online_replay import RecordingOnlineReplay
    from evo_rlt.adapters.lerobot.policies.dataset_rlt_ac import ChunkTransitionDataset
    from evo_rlt.adapters.lerobot.record.annotations import SOURCE_HUMAN
    offset=np.array([2.,.2,.1,1.,-1.,3.,12.])
    pair.policy_frame=PolicyFrame(tuple(offset),'unit-test-only','test')
    pair.prepare();pair.connect()
    np.testing.assert_allclose([pair.observation()[k] for k in KEYS],offset)
    pair.set_manual(True)
    command=pair.action()
    np.testing.assert_allclose(list(command.values()),offset/SCALE)
    class Policy:
        config=type('Config',(),dict(device='cpu',use_amp=False,chunk_length=2,action_dim=7))()
        def encode_replay_observation(self,batch):
            state=batch['observation.state']
            np.testing.assert_allclose(state.numpy()[0],offset,rtol=1e-6)
            return torch.cat([torch.zeros(1,2048),state],dim=-1),torch.zeros(1,2,7)
    replay=RecordingOnlineReplay(Policy(),lambda x:x,tmp_path/'replay',coordinate_frame=pair.policy_frame.summary())
    replay.start_episode(0)
    for _ in range(3):
        sent=pair.send(command)
        np.testing.assert_allclose(list(sent.values()),offset/SCALE)
        replay.on_frame(observation_frame={'observation.state':np.array([pair.observation()[k] for k in KEYS],np.float32)},
            action=torch.tensor(list(sent.values()),dtype=torch.float32),source_type=SOURCE_HUMAN,is_critical=True,task='test',robot_type='seeed_b601_rs_follower')
    pair.set_manual(False);pair.park()
    replay.finish_episode('success')
    ds=ChunkTransitionDataset(tmp_path/'replay')
    assert len(ds)==2
    np.testing.assert_allclose(ds[0]['exec_chunk'][0].numpy(),offset/SCALE,rtol=1e-6)
    assert ds[1]['reward_seq'].sum()==1 and ds[0]['intervention']==1
    assert json.loads((tmp_path/'replay/coordinate_frame.json').read_text())==pair.policy_frame.summary()
    with pytest.raises(ValueError,match='coordinate frame'):
        RecordingOnlineReplay(Policy(),lambda x:x,tmp_path/'replay',coordinate_frame=PolicyFrame().summary())
    (tmp_path/'replay/coordinate_frame.json').unlink()
    with pytest.raises(ValueError,match='coordinate frame'):
        RecordingOnlineReplay(Policy(),lambda x:x,tmp_path/'replay',coordinate_frame=pair.policy_frame.summary())


def test_returned_action_maps_the_actual_limited_result_not_the_policy_request(pair):
    pair.policy_frame=PolicyFrame((5.,0.,0.,0.,0.,0.,12.))
    pair.prepare();pair.connect()
    requested=pair.policy_frame.from_hardware_action(physical_to_action([200.,0.,0.,0.,0.,0.,0.]))
    sent=pair.send(requested)
    assert sent[KEYS[0]]<requested[KEYS[0]]
    np.testing.assert_allclose(action_to_physical(sent),pair.control.last_target+pair.policy_frame.offset_deg)
    pair.park()


def test_load_policy_frame_hardware_native_zero_offset_keeps_binding(registry):
    legacy = load_policy_frame(ROOT)
    native = load_policy_frame(ROOT, apply_zero_offset=False)
    assert native.offset_deg == (0.0,) * 7
    assert native.reference == legacy.reference
    assert native.reference_sha256 == legacy.reference_sha256
    sample = [12.0, 34.0, 56.0, -20.0, 5.0, -10.0, 120.0]
    np.testing.assert_allclose(native.observation(sample), sample)
    hw_action = physical_to_action(sample)
    canonical = native.from_hardware_action(hw_action)
    np.testing.assert_allclose(list(canonical.values()), list(hw_action.values()))
    np.testing.assert_allclose(list(native.to_hardware_action(canonical).values()), list(hw_action.values()))
    with pytest.raises(ValueError, match='boolean'):
        load_policy_frame(ROOT, apply_zero_offset='false')

    # Bad zero record must still be rejected even when apply_zero_offset=False.
    f = registry / 'assets/calibration/dual_rebot/current_zero_20261119.json'
    d = json.loads(f.read_text())
    d['motor_zero_write_count'] = 13
    f.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        load_policy_frame(registry, apply_zero_offset=False)


def test_recording_plan_apply_zero_offset_false_and_config_flags(tmp_path):
    from types import SimpleNamespace as NS
    from evo_rlt.cli.rebot_plan import recording_plan

    if not (ROOT / 'configs/hardware/dual_rebot_record.json').is_file():
        pytest.skip("lab-only dual_rebot_record.json absent")
    for rel in ['configs/hardware', 'assets/calibration']:
        shutil.copytree(ROOT / rel, tmp_path / rel, dirs_exist_ok=True)
    setup = tmp_path / 'configs/hardware/dual_rebot_record.json'
    cameras = json.loads(setup.read_text())['cameras']
    model = tmp_path / 'assets/models/synthetic'
    model.mkdir(parents=True)
    inputs = {'observation.state': dict(shape=[7])}
    inputs.update({'observation.images.' + c['alias']: dict(shape=[3, 224, 224]) for c in cameras})
    (model / 'config.json').write_text(
        json.dumps(dict(type='wall_oss_05', input_features=inputs, output_features={'action': dict(shape=[7])}))
    )
    (model / 'model.safetensors').write_bytes(b'synthetic')

    expected_sha = load_policy_frame(tmp_path).reference_sha256
    args = NS(
        phase_mode='always_vla',
        policy_path=str(model),
        online_replay=False,
        only_critical=False,
        start_with_teleop=False,
        vla_path=None,
        rl_token_path=None,
        encoder_output_norm=False,
        setup_json=str(setup),
        zero_reference_sha256=expected_sha,
        manual_profile=None,
        rtc=False,
        vla_ref=False,
        policy_sync_leader=False,
        apply_zero_offset=False,
    )
    plan = recording_plan(args, tmp_path)
    assert plan['apply_zero_offset'] is False
    assert plan['coordinates']['hardware_to_training_motor_offset_deg'] == [0.0] * 7
    assert plan['hardware_zero_reference_sha256'] == expected_sha

    # Wrong zero_reference_sha256 must still fail when apply_zero_offset=False.
    args_bad = NS(**{**vars(args), 'zero_reference_sha256': '0' * 64})
    with pytest.raises(ValueError, match='hardware-zero reference'):
        recording_plan(args_bad, tmp_path)

    for rel in (
        'configs/recording/screw_bulb_dual_can.json',
        'configs/recording/screw_bulb_dual_can.cluster.json',
    ):
        cfg = json.loads((ROOT / rel).read_text(encoding='utf-8'))
        assert cfg['apply_zero_offset'] is False, rel
        assert cfg['rtc'] is False, rel

    cube_cfg = json.loads((ROOT / 'configs/recording/cube2box_dual_can.json').read_text(encoding='utf-8'))
    assert cube_cfg.get('apply_zero_offset', True) is True
    assert cube_cfg['rtc'] is True


def test_online_replay_refuses_mixing_zero_offset_and_legacy_frames(tmp_path):
    from evo_rlt.adapters.lerobot.record.online_replay import RecordingOnlineReplay
    from evo_rlt.adapters.lerobot.record.annotations import SOURCE_HUMAN

    if not (ROOT / 'configs/hardware/dual_rebot_identity.json').is_file():
        pytest.skip("lab-only dual_rebot_identity.json absent")

    class Policy:
        config = type('Config', (), dict(device='cpu', use_amp=False, chunk_length=2, action_dim=7))()
        def encode_replay_observation(self, batch):
            state = batch['observation.state']
            return torch.cat([torch.zeros(1, 2048), state], dim=-1), torch.zeros(1, 2, 7)

    native_frame = load_policy_frame(ROOT, apply_zero_offset=False).summary()
    legacy_frame = load_policy_frame(ROOT, apply_zero_offset=True).summary()
    replay = RecordingOnlineReplay(Policy(), lambda x: x, tmp_path / 'replay', coordinate_frame=native_frame)
    replay.start_episode(0)
    for _ in range(3):
        replay.on_frame(
            observation_frame={'observation.state': np.zeros(7, np.float32)},
            action=torch.zeros(7, dtype=torch.float32),
            source_type=SOURCE_HUMAN,
            is_critical=True,
            task='test',
            robot_type='seeed_b601_rs_follower',
        )
    replay.finish_episode('success')
    with pytest.raises(ValueError, match='coordinate frame'):
        RecordingOnlineReplay(Policy(), lambda x: x, tmp_path / 'replay', coordinate_frame=legacy_frame)
