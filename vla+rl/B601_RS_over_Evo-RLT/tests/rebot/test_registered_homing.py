"""Registered arm gates with simulated I/O; never opens CAN or enables a motor."""
import copy
import json
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace as NS

import pytest

from evo_rlt.adapters.lerobot.rebot import registered_arm as mod
from evo_rlt.adapters.lerobot.rebot import lifecycle
from evo_rlt.adapters.lerobot.rebot.joints import JOINTS

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def registry(tmp_path):
    required = ('configs/hardware/dual_rebot_identity.json',
                'assets/calibration/dual_rebot', 'assets/calibration/b601_rs_rebot102/follower1')
    missing = [rel for rel in required if not (ROOT / rel).exists()]
    if missing:
        pytest.skip(f"lab-only hardware registry files absent: {missing}")
    for rel in required:
        source, dest = ROOT/rel, tmp_path/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir(): shutil.copytree(source, dest)
        else: shutil.copy2(source, dest)
    return tmp_path


def test_role_registration_uses_independent_user_requested_calibration(registry):
    follower = mod.registration('follower', registry)
    leader = mod.registration('leader', registry)
    assert follower['interface'] == 'can0' and leader['interface'] == 'can1'
    assert follower['calibration'] != leader['calibration']
    assert follower['calibration'].read_bytes() == leader['calibration'].read_bytes()
    assert not leader['calibration'].is_symlink()
    assert set(follower['motor_identities'].values()).isdisjoint(leader['motor_identities'].values())


@pytest.mark.parametrize('change', ['uid_missing','uid_duplicate','port_duplicate','host','path_escape'])
def test_bad_identity_inventory_fails_closed(registry, change):
    p = registry/'configs/hardware/dual_rebot_identity.json'
    doc = json.loads(p.read_text()); arm = doc['roles']['leader']
    if change == 'uid_missing':arm['motor_identities']['1'] = None
    if change == 'uid_duplicate':arm['motor_identities']['1'] = doc['roles']['follower']['motor_identities']['1']
    if change == 'port_duplicate':arm['interface'] = 'can0'
    if change == 'host':arm['host_id'] = 1
    if change == 'path_escape':arm['calibration_survey'] = '../../../../outside.json'
    p.write_text(json.dumps(doc))
    with pytest.raises(RuntimeError):mod.registration('leader', registry)


def test_calibration_modification_is_rejected(registry):
    arm = mod.registration('leader', registry)
    arm['calibration'].write_text('{}')
    with pytest.raises(RuntimeError, match='checksum'):mod.registration('leader', registry)


@pytest.mark.parametrize('bad', ['missing','different','inconsistent','swapped'])
def test_identity_requires_each_motor_in_both_fresh_rounds(monkeypatch,registry,bad):
    arm = mod.registration('leader',registry)
    actual = {i:[[uid],[uid]] for i,uid in arm['motor_identities'].items()}
    if bad == 'missing':actual['3'][1] = []
    if bad == 'different':actual['3'] = [['1234567890abcdef'],['1234567890abcdef']]
    if bad == 'inconsistent':actual['3'][0].append('1234567890abcdef')
    if bad == 'swapped':actual['1'],actual['2'] = actual['2'],actual['1']
    monkeypatch.setattr(mod,'link_snapshot',lambda _:7)
    monkeypatch.setattr(mod,'identity_rounds',lambda _,**kw:actual)
    with pytest.raises(RuntimeError,match='identity'):mod.verify_live_identity(arm)


def test_link_reenumeration_prevents_connection(monkeypatch,registry):
    arm = mod.registration('leader',registry)
    indices = iter([7,8])
    monkeypatch.setattr(mod,'link_snapshot',lambda _:next(indices))
    monkeypatch.setattr(mod,'identity_rounds',lambda _,**kw:{i:[[uid],[uid]] for i,uid in arm['motor_identities'].items()})
    with pytest.raises(RuntimeError,match='changed'):mod.verify_live_identity(arm)


def test_wrong_port_rejected_before_identity_requests(monkeypatch,registry):
    arm = mod.registration('leader',registry)
    monkeypatch.setattr(mod,'registration',lambda _:arm)
    monkeypatch.setattr(mod,'verify_live_identity',lambda _:pytest.fail('wrong port probed'))
    with pytest.raises(RuntimeError,match='configuration'):
        mod.verify_config(NS(can_adapter='socketcan',port='can0'),'leader')


def test_preflight_reports_all_outside_limits_without_writes(monkeypatch,registry):
    from evo_rlt.adapters.lerobot.rebot import disabled_startup
    arm = mod.registration('leader',registry); calls = []
    rows = {i:dict(mode=0,flags=0,vbus=48.,temperature_c=26.,velocity=0.,position_deg=1.) for i in range(1,8)}
    rows[2]['position_deg'] = -3.1; rows[3]['position_deg'] = -1.1; rows[7]['position_deg'] = -2.1
    class ReadOnly:
        def __init__(self,channel): assert channel == 'can1'
        def sample(self):calls.append('read');return copy.deepcopy(rows)
        def acknowledge(self,*_):pytest.fail('fault cleared')
        def close(self):calls.append('close')
    monkeypatch.setattr(mod,'verify_live_identity',lambda _: {})
    monkeypatch.setattr(disabled_startup,'StartupTelemetry',ReadOnly)
    report = mod.read_only_health(arm)
    assert calls == ['read','read','read','close']
    assert len(report['blockers']) == 3
    assert any('shoulder_lift=-3.100' in s for s in report['blockers'])
    assert any('gripper=-2.100' in s for s in report['blockers'])
    assert any('elbow_flex=-1.100' in s for s in report['blockers'])
    assert not report['motor_enable_or_motion_sent']


@pytest.mark.parametrize('reason',['unregistered','identity_failed','cancelled'])
def test_real_can1_factory_never_opens_driver_on_admission_failure(monkeypatch,tmp_path,reason):
    plugin = pytest.importorskip('lerobot_robot_seeed_b601')
    import motorbridge
    from contextlib import nullcontext
    from evo_rlt.adapters.lerobot.rebot import access
    monkeypatch.setattr(access,'require_hardware_available',lambda *a:None)
    monkeypatch.setattr(access,'control_locks',lambda:nullcontext())
    monkeypatch.setattr(motorbridge,'Controller',lambda **_:pytest.fail('driver opened'))
    stopped = threading.Event()
    def verify(*_,**kwargs):
        if reason == 'identity_failed':raise RuntimeError('identity mismatch')
        stopped.set()
        return {'interface':'can1','calibration_sha256':'offline'}
    monkeypatch.setattr(mod,'verify_config',verify)
    robot = lifecycle.make_follower(plugin.SeeedB601RSFollowerConfig(
        id='offline',port='can1',calibration_dir=tmp_path,cameras={}),lambda *a,**k:None,
        registered_role=None if reason == 'unregistered' else 'leader',stop_event=stopped)
    robot.calibration = {'existing':True}
    with pytest.raises(RuntimeError):robot.connect()
    assert not robot.sft_home.enabled and robot.bus is None


def test_uid_probe_transmits_only_reads_and_ignores_echo(monkeypatch):
    import struct
    import socket
    pending, sent = [], []
    class Bus:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def bind(self,address):assert address == ('can1',)
        def setblocking(self,value):assert value is False
        def send(self,packet):
            aid,dlc,data=struct.unpack('=IB3x8s',packet)
            mid=aid&255
            assert aid == 0x8000fd00 | mid and 1<=mid<=7 and dlc==8 and data==bytes(8)
            sent.append(mid)
            # A local echo with a wrong UID is never motor identity evidence.
            pending.append((struct.pack('=IB3x8s',0x800000fe|(mid<<8),8,b'bad-echo'),socket.MSG_DONTROUTE))
            pending.append((struct.pack('=IB3x8s',0x800000fe|(mid<<8),8,bytes([mid])*8),0))
            return len(packet)
        def recvmsg(self,n):
            data,flags=pending.pop(0)
            return data,[],flags,('can1',)
        def recv(self,n):return pending.pop(0)[0]
    monkeypatch.setattr(mod.socket,'socket',lambda *a,**k:Bus())
    monkeypatch.setattr(mod.select,'select',lambda readers,*_:(readers if pending else [],[],[]))
    # Advance a synthetic monotonic clock so this test has no timing dependency.
    ticks=iter(i*.01 for i in range(10000))
    monkeypatch.setattr(mod.time,'monotonic',lambda:next(ticks))
    found=mod.identity_rounds('can1')
    assert sent == list(range(1,8))*2
    assert found == {str(i):[[bytes([i]*8).hex()],[bytes([i]*8).hex()]] for i in range(1,8)}




def test_leader_limits_preserve_measured_hold_and_native_path(registry):
    import numpy as np
    from evo_rlt.adapters.lerobot.rebot.home_geometry import B601HomeGeometry
    from evo_rlt.adapters.lerobot.rebot.front_home import plan_home
    arm=mod.registration('leader',registry)
    limits=mod.joint_limits(arm)
    follower=mod.joint_limits(mod.registration('follower',registry))
    assert limits['shoulder_lift']==(-1.,170)
    assert limits['elbow_flex']==(-1.,200)
    assert limits['gripper']==(-1.,270)
    assert all(follower[j][0]==-1 for j in ['shoulder_lift','elbow_flex','gripper'])
    assert all(limits[j][1]==follower[j][1] for j in JOINTS)
    pose=np.array([36.99,1.88,.16,-2.66,-.38,0.,1.15])
    geometry=B601HomeGeometry()
    robot=NS(config=NS(joint_limits=limits,joint_directions=dict(zip(JOINTS,geometry.scale))))
    action=lifecycle.measured_hold_action(robot,pose)
    sent=np.array([action[j+'.pos'] for j in JOINTS])*geometry.scale
    assert np.allclose(sent,pose,rtol=0,atol=1e-12)
    path=plan_home(geometry,pose,[limits[j] for j in JOINTS])
    assert np.array_equal(path.start,pose[:6])
    assert path.planned_max_x_m<=.50
    bad=pose.copy();bad[2]=-1.02
    with pytest.raises(RuntimeError,match='outside'):lifecycle.measured_hold_action(robot,bad)


@pytest.mark.parametrize('lower',[{'shoulder_lift':float('nan')},{'gripper':-50.},
    {'gripper':True},{'wrist_yaw':-2.},{'gripper':1.}])
def test_limit_override_is_narrow_and_finite(lower):
    with pytest.raises(RuntimeError):mod.joint_limits({'role':'leader','joint_lower_limits_deg':lower})


def test_follower_limit_override_and_unapproved_driver_limits_are_rejected(monkeypatch,registry):
    with pytest.raises(RuntimeError):
        mod.joint_limits({'role':'follower','joint_lower_limits_deg':{'gripper':-2.}})
    arm=mod.registration('leader',registry)
    monkeypatch.setattr(mod,'registration',lambda _:arm)
    config=NS(joint_limits=mod.joint_limits({'role':'leader'}))
    config.joint_limits['shoulder_pan']=(-180,180)
    with pytest.raises(RuntimeError):mod.apply_registered_limits(config,'leader')


def test_check_only_rejects_legacy_negative_pose_under_shared_limits(monkeypatch,registry):
    from evo_rlt.adapters.lerobot.rebot import disabled_startup
    arm=mod.registration('leader',registry)
    pose=[36.99,-1.88,-.16,-2.66,-.38,0.,-1.15]
    rows={i:dict(mode=0,flags=0,vbus=48.,temperature_c=26.,velocity=0.,position_deg=p)
          for i,p in enumerate(pose,1)}
    class ReadOnly:
        def __init__(self,channel):assert channel=='can1'
        def sample(self):return copy.deepcopy(rows)
        def close(self):pass
    monkeypatch.setattr(mod,'verify_live_identity',lambda _: {})
    monkeypatch.setattr(disabled_startup,'StartupTelemetry',ReadOnly)
    report=mod.read_only_health(arm)
    assert len(report['blockers'])==2
    assert any('shoulder_lift=-1.880deg outside [-1.000, 170.000]deg' in x for x in report['blockers'])
    assert any('gripper=-1.150deg outside [-1.000, 270.000]deg' in x for x in report['blockers'])
    assert report['joint_limits_deg']==mod.joint_limits(arm)


@pytest.mark.parametrize('position,accepted', [
    (-1.,True),(-1.-720./65535.,True),(-1.0111,False),
    (270.+720./65535.,True),(270.0111,False),
])
def test_disabled_status_allows_only_half_a_position_code_at_limits(monkeypatch,registry,position,accepted):
    from evo_rlt.adapters.lerobot.rebot import disabled_startup
    arm=mod.registration('follower',registry)
    rows={i:dict(mode=0,flags=0,vbus=48.,temperature_c=25.,velocity=0.,position_deg=1.) for i in range(1,8)}
    rows[7]['position_deg']=position
    class ReadOnly:
        def __init__(self,channel):assert channel=='can0'
        def sample(self):return copy.deepcopy(rows)
        def close(self):pass
    monkeypatch.setattr(mod,'verify_live_identity',lambda _: {})
    monkeypatch.setattr(disabled_startup,'StartupTelemetry',ReadOnly)
    report=mod.read_only_health(arm)
    assert (not report['blockers'])==accepted
    assert report['joint_limits_deg']['gripper']==(-1,270)
    assert all(sample[7]['position_deg']==position for sample in report['samples'])
    assert not report['motor_enable_or_motion_sent']
