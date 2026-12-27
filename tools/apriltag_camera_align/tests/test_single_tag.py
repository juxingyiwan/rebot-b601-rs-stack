import threading
import time
from types import SimpleNamespace
import numpy as np
import pytest
from apriltag_align_live import Tracker,parse_args,create_app
from test_alignment import make_tracker,known_pose,project,feed,render_tag


def analytic_feed(tracker,pose):
    tracker.detector=SimpleNamespace(detectMarkers=lambda frame:([project(pose).reshape(1,4,2).astype(np.float32)],np.array([[0]],np.int32),[]))
    feed(tracker,np.full((720,1280,3),255,np.uint8))


def test_orientation_goal_ignores_translation_but_detects_rotation(tmp_path):
    tracker=make_tracker(tmp_path)
    analytic_feed(tracker,known_pose())
    tracker.action('orientation_goal',{})
    assert tracker.goal['orientation_only']
    moved=known_pose();moved[0,3]+=.025
    analytic_feed(tracker,moved)
    assert tracker.state['matched']
    assert tracker.state['error']['distance_mm']>24
    rotated=known_pose(rpy=(170,5,18))
    analytic_feed(tracker,rotated)
    assert not tracker.state['matched']
    assert tracker.state['error']['rotation_deg']>8
    tracker.goal=None;tracker.load_goal()
    assert tracker.goal['orientation_only']


def test_no_intrinsics_records_only_an_image_target(tmp_path):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag())
    tracker.action('orientation_goal',{})
    assert tracker.goal['kind']=='image'
    assert 'T_tag_camera' not in tracker.goal
    feed(tracker,render_tag())
    assert tracker.state['image_matched'] and not tracker.state['matched']
    with pytest.raises(ValueError,match='内参'):tracker.action('save',{})


def test_image_reference_never_uses_unreliable_assumed_intrinsics_pose(tmp_path,monkeypatch):
    def forbidden_pose(*args,**kwargs):
        raise AssertionError('Image matching must not fit a 3D pose without calibrated intrinsics')
    monkeypatch.setattr('apriltag_align_live.estimate',forbidden_pose)
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag())
    assert tracker.state['valid'] and tracker.state['stable']
    assert tracker.state['status']=='PREVIEW'
    assert 'camera_rpy_deg' not in tracker.state and 'T_tag_camera' not in tracker.state
    tracker.action('orientation_goal',{})
    feed(tracker,render_tag())
    assert tracker.state['image_matched'] and not tracker.state['matched']
    feed(tracker,np.full((720,1280,3),255,np.uint8),1)
    assert not tracker.state['valid']


def test_saved_reference_is_visible_after_paused_restart_without_camera(tmp_path,monkeypatch):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag())
    tracker.action('orientation_goal',{})
    def no_camera(*args):raise AssertionError('Must not open camera to read reference metadata')
    monkeypatch.setattr('apriltag_align_live.cv2.VideoCapture',no_camera)
    restarted=Tracker(parse_args(['--camera','/dev/test','--data-dir',str(tmp_path),'--start-paused']))
    state=restarted.snapshot()
    assert state['saved_goal']['kind']=='image'
    assert state['saved_goal']['created_at']==tracker.goal['created_at']
    assert state['goal'] is None and not state['valid'] and not state['camera_open']


def test_paused_startup_never_opens_camera(tmp_path,monkeypatch):
    calls=[]
    monkeypatch.setattr('apriltag_align_live.cv2.VideoCapture',lambda *a: calls.append(a))
    tracker=Tracker(parse_args(['--camera','/dev/test','--data-dir',str(tmp_path),'--start-paused']))
    thread=threading.Thread(target=tracker.run)
    thread.start()
    try:
        deadline=time.monotonic()+2
        while tracker.state['status']!='CAMERA_PAUSED' and time.monotonic()<deadline:time.sleep(.01)
        assert tracker.state['status']=='CAMERA_PAUSED'
        assert not calls
        assert not tracker.snapshot()['camera_open']
        client=create_app(tracker).test_client()
        html=client.get('/').get_data(as_text=True)
        assert '单码相机朝向校准' in html
        assert 'environmentSave' not in html
        assert client.get('/frame.jpg').status_code==503
    finally:
        tracker.stop.set();thread.join(timeout=2)
    assert not thread.is_alive()


def test_camera_release_and_resume_with_fake_capture(tmp_path,monkeypatch):
    captures=[]
    class FakeCapture:
        def __init__(self,*args):self.released=False;captures.append(self)
        def isOpened(self):return not self.released
        def set(self,*args):return True
        def get(self,*args):return 0
        def read(self):return True,np.full((720,1280,3),255,np.uint8)
        def release(self):self.released=True
    monkeypatch.setattr('apriltag_align_live.cv2.VideoCapture',FakeCapture)
    tracker=Tracker(parse_args(['--camera','/dev/test','--data-dir',str(tmp_path)]))
    thread=threading.Thread(target=tracker.run);thread.start()
    def wait_for(predicate):
        deadline=time.monotonic()+3
        while not predicate() and time.monotonic()<deadline:time.sleep(.01)
        assert predicate()
    try:
        wait_for(lambda:tracker.frame_number>0)
        tracker.action('camera_stop',{})
        wait_for(lambda:not tracker.capture_open and captures[0].released)
        assert tracker.raw is None and tracker.jpeg is None
        assert not tracker.snapshot()['valid']
        with pytest.raises(ValueError):tracker.action('orientation_goal',{})
        tracker.action('camera_start',{})
        wait_for(lambda:len(captures)==2 and tracker.capture_open)
    finally:
        tracker.stop.set();thread.join(timeout=3)
    assert not thread.is_alive()
    assert all(cap.released for cap in captures)
