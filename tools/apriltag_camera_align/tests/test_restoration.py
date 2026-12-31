import copy
import json
from pathlib import Path
import time
import zipfile
import cv2
import numpy as np
import pytest
from restoration import EnvironmentRestore, load_layout
from manage_environment import import_bundle
from pose import from_rpy, inverse, object_points

LAYOUT = Path(__file__).resolve().parents[1] / 'environment_layout.json'
K = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])
D = np.zeros(5)
CONTEXT = dict(camera='/dev/test-environment', image_size=[1280, 720], intrinsics_fingerprint='test-metric', calibrated=True)
POSITIONS = {10:(0,0,0),11:(.45,0,0),12:(0,-.32,0),1:(.23,-.12,.04),0:(.08,-.08,0),2:(.43,-.08,0),3:(.08,-.26,0),4:(.43,-.26,0)}


def observation(camera_shift=0, object_shift=None, missing=(), duplicate=None):
    layout = load_layout(LAYOUT)
    camera = np.eye(4)
    camera[:3,:3] = from_rpy([175,3,2])
    camera[:3,3] = [.22+camera_shift,-.12,.80]
    camera_from_root = inverse(camera)
    corners, ids = [], []
    for spec in layout['markers']:
        marker_id = spec['id']
        if marker_id not in POSITIONS or marker_id in missing:
            continue
        root_from_marker = np.eye(4)
        root_from_marker[:3,3] = POSITIONS[marker_id]
        if object_shift and marker_id in object_shift:
            root_from_marker[:3,3] += object_shift[marker_id]
        pose = camera_from_root @ root_from_marker
        pts = cv2.projectPoints(object_points(spec['size_mm']/1000), cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],K,D)[0].reshape(1,4,2)
        corners.append(pts); ids.append([marker_id])
        if duplicate == marker_id:
            corners.append(pts+10); ids.append([marker_id])
    return corners,np.array(ids,dtype=np.int32)


def feed(env, context=CONTEXT, **kwargs):
    corners, ids = observation(**kwargs)
    start = max(time.monotonic(),(env.last_time or 0)+.05)
    for i in range(22):
        env.update(corners,ids,(720,1280,3),K,D,context,start+i*.05)


def save(env):
    return env.save(np.full((720,1280,3),180,np.uint8),'迁前测试','仅合成测试，不是真机基准',True,K,D)


def ready(tmp_path, metric=True):
    env = EnvironmentRestore(tmp_path,LAYOUT)
    ctx = dict(CONTEXT,calibrated=metric,intrinsics_fingerprint='test-metric' if metric else 'test-estimate')
    feed(env,ctx)
    assert env.report['can_capture'], env.report
    identifier=save(env)
    feed(env,ctx)
    assert env.report['all_geometry_matched'],env.report
    return env,ctx,identifier


def test_single_cloth_tag_cannot_be_environment_reference(tmp_path):
    env=EnvironmentRestore(tmp_path,LAYOUT)
    feed(env,missing=(10,11,12,1,2,3,4))
    assert not env.report['can_capture']
    with pytest.raises(ValueError,match='必需标记'):
        save(env)
    assert not env.list_baselines()


def test_metric_reference_cancels_camera_motion(tmp_path):
    env,ctx,_=ready(tmp_path)
    feed(env,ctx,camera_shift=.025)
    assert not env.report['camera_ready'] and not env.report['all_geometry_matched']
    assert env.report['camera_error']['translation_mm'][0] == pytest.approx(-25,abs=.01)
    for row in env.report['rows']:
        if row['required']:
            assert row['error']['distance_mm'] < .01
    assert env.report['reference_integrity']


def test_robot_shift_cannot_be_hidden_by_camera_alignment(tmp_path):
    env,ctx,_=ready(tmp_path)
    feed(env,ctx,object_shift={1:[.03,0,0]})
    assert env.report['camera_ready']
    assert not env.report['robot_ready']
    row=next(x for x in env.report['rows'] if x['id']==1)
    assert row['error']['translation_mm'][0] == pytest.approx(-30,abs=.01)


def test_cloth_corner_shift_blocks_cloth_completion(tmp_path):
    env,ctx,_=ready(tmp_path)
    feed(env,ctx,object_shift={3:[.025,0,0]})
    assert env.report['camera_ready'] and env.report['robot_ready']
    assert not env.report['cloth_ready']


def test_table_anchor_slip_rejected(tmp_path):
    env,ctx,_=ready(tmp_path)
    feed(env,ctx,object_shift={11:[.03,0,0]})
    assert not env.report['reference_integrity']
    assert not env.report['camera_ready']


@pytest.mark.parametrize('kwargs',[{'missing':(10,)},{'duplicate':10},{'missing':(1,)},{'missing':(3,)}])
def test_lost_or_duplicate_marker_cannot_remain_green(tmp_path,kwargs):
    env,ctx,_=ready(tmp_path)
    feed(env,ctx,**kwargs)
    assert not env.report['all_geometry_matched']
    assert not env.report['can_capture']


def test_image_mode_never_exports_fake_metric_transforms(tmp_path):
    env,ctx,identifier=ready(tmp_path,False)
    manifest=env.baseline
    assert manifest['mode']=='image' and manifest['T_root_camera'] is None
    assert all('T_root_marker' not in item for item in manifest['markers'].values())
    assert not (env.data/'baselines'/identifier/'camera_intrinsics.json').exists()
    feed(env,ctx,camera_shift=.03)
    assert not env.report['camera_ready']
    assert env.report['reference_integrity'] is None


def test_stale_and_context_changes_clear_success(tmp_path):
    env,ctx,_=ready(tmp_path)
    state=env.snapshot(fresh=False)
    assert not state['all_geometry_matched'] and not state['rows']
    new_ctx=dict(ctx,camera='/dev/another')
    feed(env,new_ctx)
    assert env.baseline is None and not env.report['all_geometry_matched']


def test_bundle_roundtrip_and_no_overwrite(tmp_path):
    env,ctx,identifier=ready(tmp_path/'source')
    bundle=env.export(identifier)
    dest=import_bundle(bundle,tmp_path/'target')
    assert dest.name==identifier
    target=EnvironmentRestore(tmp_path/'target',LAYOUT)
    target.context=ctx
    target.load(identifier)
    feed(target,ctx)
    assert target.report['all_geometry_matched']
    with pytest.raises(ValueError,match='已存在'):
        import_bundle(bundle,tmp_path/'target')


def test_bundle_rejects_path_traversal(tmp_path):
    path=tmp_path/'bad.zip'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('../../oops','bad')
        archive.writestr('manifest.json','{}')
        archive.writestr('reference.jpg','bad')
    with pytest.raises(ValueError):
        import_bundle(path,tmp_path/'target')


def test_baseline_optics_mismatch_and_mount_confirmation(tmp_path):
    env,ctx,identifier=ready(tmp_path)
    with pytest.raises(ValueError,match='硬质台面'):
        env.save(np.zeros((720,1280,3),np.uint8),'','',False,K,D)
    env.context=dict(ctx,intrinsics_fingerprint='changed')
    with pytest.raises(ValueError,match='不匹配'):
        env.load(identifier)


def test_invalid_camera_transform_rejected(tmp_path):
    env,ctx,identifier=ready(tmp_path)
    path=env.data/'baselines'/identifier/'manifest.json'
    manifest=json.loads(path.read_text())
    manifest['T_root_camera'][0][0]=20
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='矩阵无效'):
        env.load(identifier)


def test_expired_capture_rejected(tmp_path):
    env=EnvironmentRestore(tmp_path,LAYOUT)
    feed(env)
    env.last_time=time.monotonic()-2
    with pytest.raises(ValueError,match='过期'):
        save(env)


def test_environment_http_save_download_reload_and_stale(tmp_path,monkeypatch):
    import io
    import re
    from apriltag_align_live import Tracker,create_app,parse_args
    tracker=Tracker(parse_args(['--camera','/dev/test-environment','--data-dir',str(tmp_path),'--environment-layout',str(LAYOUT)]))
    env=tracker.restoration
    ctx=dict(CONTEXT,calibrated=False,intrinsics_fingerprint='test-estimate')
    feed(env,ctx)
    tracker.raw=np.full((720,1280,3),180,np.uint8)
    tracker.context=ctx
    tracker.camera_model=K,D,False
    tracker.state={'status':'PREVIEW','valid':False}
    tracker.frame_time=time.monotonic()
    monkeypatch.setattr('apriltag_align_live.subprocess.run',lambda *a,**kw: type('Result',(),{'returncode':0,'stdout':'focus_absolute: value=100'})())
    client=create_app(tracker).test_client()
    html=client.get('/').get_data(as_text=True)
    token=re.search("const token='([^']+)'",html).group(1)
    headers={'X-Action-Token':token}
    assert client.get('/api/environment/baselines').json==[]
    assert client.get('/environment/reference.jpg').status_code==404
    response=client.post('/api/action/environment_save',headers=headers,json={'mounts_checked':True,'label':'HTTP合成基准','notes':'测试'})
    assert response.status_code==200,response.json
    identifier=response.json['baseline_id']
    bundle=client.get(response.json['download'])
    assert bundle.status_code==200
    with zipfile.ZipFile(io.BytesIO(bundle.data)) as archive:
        manifest=json.loads(archive.read('baselines/'+identifier+'/manifest.json'))
        assert manifest['device_settings']['uvc_controls_text']=='focus_absolute: value=100'
        assert manifest['mode']=='image'
    assert client.get('/environment/reference.jpg').status_code==200
    assert len(client.get('/api/environment/baselines').json)==1
    assert client.post('/api/action/environment_load',headers=headers,json={'id':identifier}).status_code==200
    feed(env,ctx)
    tracker.frame_time=time.monotonic()-2
    state=client.get('/api/state').json
    assert not state['restoration']['all_geometry_matched']
    assert client.post('/api/action/environment_save',headers=headers,json={'mounts_checked':True}).status_code==409
    assert client.get('/environment/bundle/not-an-id.zip').status_code==404
