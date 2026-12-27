import hashlib
import json
import re
import time
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pytest
from apriltag_align_live import Tracker,parse_args
from pose import atomic_json
from view_rehearsal import PhotoReference,create_app

ROOT=Path(__file__).resolve().parents[1]
IDENTIFIER='view_20261026_052419_12345678'
CAMERA='/dev/photo-test'
CONTEXT=dict(camera=CAMERA,image_size=[160,120],intrinsics_fingerprint='photo-test',calibrated=False)


def fixture(tmp_path):
    directory=tmp_path/'view_references'/'baselines'/IDENTIFIER
    directory.mkdir(parents=True)
    im=np.full((120,160,3),70,np.uint8)
    cv2.rectangle(im,(20,20),(60,60),(240,220,80),-1)
    cv2.imwrite(str(directory/'reference.jpg'),im)
    manifest=dict(schema_version=1,id=IDENTIFIER,mode='photo_reference',label='test',context=CONTEXT,
                  image_sha256=hashlib.sha256((directory/'reference.jpg').read_bytes()).hexdigest())
    atomic_json(directory/'manifest.json',manifest)
    ref=PhotoReference(tmp_path,IDENTIFIER,CAMERA)
    tracker=Tracker(parse_args(['--camera',CAMERA,'--data-dir',str(tmp_path),'--environment-layout',str(ROOT/'environment_layout.json')]))
    tracker.context=CONTEXT
    tracker.camera_model=np.eye(3),np.zeros(5),False
    tracker.raw=im.copy()
    tracker.frame_time=time.monotonic()
    tracker.state={'status':'TAG_NOT_FOUND','valid':False}
    client=create_app(tracker,ref).test_client()
    token=re.search("const token='([^']+)'",client.get('/').get_data(as_text=True)).group(1)
    return ref,tracker,client,{'X-Action-Token':token}


def test_reference_hash_camera_and_context_checks(tmp_path):
    ref,tracker,client,headers=fixture(tmp_path)
    with pytest.raises(ValueError,match='不是'):
        PhotoReference(tmp_path,IDENTIFIER,'/dev/other')
    with pytest.raises(ValueError,match='不一致'):
        ref.check_context(dict(CONTEXT,image_size=[320,240]))
    (ref.directory/'reference.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError,match='校验失败'):
        PhotoReference(tmp_path,IDENTIFIER,CAMERA)


def test_comparison_is_unwarped_and_does_not_modify_reference(tmp_path):
    ref,_,_,_=fixture(tmp_path)
    original=ref.image.copy()
    current=np.zeros_like(original)
    assert np.array_equal(ref.render(current,'blend',1),original)
    assert np.array_equal(ref.render(current,'blend',0),current)
    split=ref.render(current,'split',split=.5)
    assert np.array_equal(split[:,:78],original[:,:78])
    assert np.array_equal(split[:,82:],current[:,82:])
    edges=ref.render(current,'edges')
    assert np.array_equal(edges[~ref.edges],current[~ref.edges])
    assert np.array_equal(ref.image,original)
    with pytest.raises(ValueError):ref.render(current,'blend',float('nan'))


def test_photo_without_tag_has_no_automatic_pass_and_stale_frames_fail(tmp_path):
    ref,tracker,client,headers=fixture(tmp_path)
    state=client.get('/api/state').json
    assert state['fresh'] and state['automatic_match_available'] is False
    assert client.get('/frame.jpg?mode=blend').status_code==200
    tracker.frame_time=time.monotonic()-2
    assert client.get('/api/state').json['fresh'] is False
    assert client.get('/frame.jpg').status_code==503
    assert client.post('/api/action/checkpoint',headers=headers,json={}).status_code==409


def test_checkpoint_cannot_overwrite_baseline_and_roundtrip_bundle(tmp_path):
    ref,tracker,client,headers=fixture(tmp_path)
    before=(ref.directory/'manifest.json').read_bytes(),(ref.directory/'reference.jpg').read_bytes()
    assert client.post('/api/action/checkpoint',json={}).status_code==403
    response=client.post('/api/action/checkpoint',headers=headers,json={'notes':'check only'})
    assert response.status_code==200,response.json
    assert client.get(response.json['download']).status_code==200
    assert before==((ref.directory/'manifest.json').read_bytes(),(ref.directory/'reference.jpg').read_bytes())
    with zipfile.ZipFile(ref.bundle()) as archive:
        assert json.loads(archive.read(IDENTIFIER+'/manifest.json'))['mode']=='photo_reference'
    tracker.context=dict(CONTEXT,intrinsics_fingerprint='changed')
    assert client.get('/frame.jpg').status_code==503
    assert client.post('/api/action/checkpoint',headers=headers,json={}).status_code==409
