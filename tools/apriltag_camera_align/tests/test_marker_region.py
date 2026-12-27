import time
import cv2
import numpy as np
import pytest
from apriltag_align_live import parse_args
from marker_region import MarkerRegion
from tag_comparison import compare_corners
from test_alignment import make_tracker, feed


def square(x, y, size=40):
    return np.array([[x, y], [x+size, y], [x+size, y+size], [x, y+size]], dtype=float)


def duplicate_frame():
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 160)
    frame = np.full((720, 1280, 3), 255, np.uint8)
    for x in (200, 700):
        frame[200:360, x:x+160] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return frame


def test_default_size_is_actual_30mm():
    assert parse_args([]).tag_size_mm == 30


def test_known_duplicate_scene_requires_selection_even_with_only_one_visible():
    r = MarkerRegion(require_selection=True)
    a = square(100,100)
    assert r.choose([a], [[0]], 0, 640,480,1)[0] is None
    r.set([.1,.1,.3,.5])
    assert r.choose([a], [[0]], 0, 640,480,1.1)[0] is not None
    r.clear()
    assert r.choose([a], [[0]], 0, 640,480,1.2)[0] is None


def test_two_same_ids_selected_in_full_image_coordinates_can_update_reference(tmp_path):
    t = make_tracker(tmp_path, False)
    frame = duplicate_frame()
    feed(t, frame)
    assert t.state['status'] == 'DUPLICATE_ID'
    with pytest.raises(ValueError):
        t.action('orientation_goal', {})
    t.action('selection_roi', {'roi': [.12, .2, .34, .6]})
    assert not t.state['valid'] and not t.history
    feed(t, frame)
    assert t.state['stable'] and t.state['valid']
    assert np.allclose(np.mean(t.state['corners'], axis=0), [279.5, 279.5], atol=1)
    t.action('orientation_goal', {})
    feed(t, frame)
    assert t.state['image_matched']
    assert t.state['comparison']['rms_px'] < .01
    assert t.goal['selection_roi_at_capture'] == [.12, .2, .34, .6]
    t.action('selection_roi', {'roi': [.05, .05, .95, .95]})
    feed(t, frame)
    assert t.state['status'] == 'DUPLICATE_ID' and not t.state['valid']
    with pytest.raises(ValueError):
        t.action('orientation_goal', {})


def test_duplicate_seen_requires_explicit_selection_even_if_one_disappears():
    r = MarkerRegion()
    a, b = square(100, 100), square(300, 100)
    assert r.choose([a,b], [[0],[0]], 0, 640, 480, 1)[0] is None
    assert r.choose([b], [[0]], 0, 640, 480, 1.1)[0] is None
    r.set([.1, .1, .3, .5])
    selected, _, _ = r.choose([a,b], [[0],[0]], 0, 640, 480, 1.2)
    assert np.array_equal(selected, a)


@pytest.mark.parametrize('cause', ['loss', 'jump', 'two_inside'])
def test_lost_selection_never_falls_back_to_another_identical_id(cause):
    r = MarkerRegion()
    r.set([0, 0, .9, .9])
    a, b = square(100, 100), square(300, 100)
    assert r.choose([a], [[0]], 0, 640, 480, 1)[0] is not None
    if cause == 'loss':
        assert r.choose([], None, 0, 640, 480, 1.5)[0] is None
    elif cause == 'jump':
        assert r.choose([b], [[0]], 0, 640, 480, 1.1)[0] is None
    else:
        assert r.choose([a,b], [[0],[0]], 0, 640, 480, 1.1)[0] is None
    assert r.lost
    assert r.choose([a], [[0]], 0, 640, 480, 1.6)[0] is None
    r.set([.1, .1, .3, .5])
    assert r.choose([a,b], [[0],[0]], 0, 640, 480, 1.7)[0] is not None


def test_whole_tag_must_be_inside_region():
    r = MarkerRegion()
    r.set([.1, .1, .2, .3])
    assert r.choose([square(100,100)], [[0]], 0, 640, 480, 1)[0] is None


@pytest.mark.parametrize('roi', [None, [], [.2,.2,.1,.3], [0,0,2,1], [0,0,float('nan'),1], [0,0,.001,.1]])
def test_invalid_selection_rejected(roi):
    with pytest.raises(ValueError):
        MarkerRegion().set(roi)


def test_selection_requires_fresh_enabled_stream_and_does_not_open_camera(tmp_path, monkeypatch):
    t = make_tracker(tmp_path, False)
    monkeypatch.setattr('apriltag_align_live.cv2.VideoCapture', lambda *a: pytest.fail('Must not open camera'))
    with pytest.raises(ValueError):
        t.action('selection_roi', {'roi': [.1,.1,.4,.4]})
    feed(t, duplicate_frame())
    t.frame_time = time.monotonic()-2
    with pytest.raises(ValueError):
        t.action('selection_roi', {'roi': [.1,.1,.4,.4]})
    t.frame_time = time.monotonic()
    t.action('selection_roi', {'roi': [.1,.1,.4,.6]})
    t.action('camera_stop', {})
    assert t.marker_region.roi is None
    with pytest.raises(ValueError):
        t.action('selection_roi', {'roi': [.1,.1,.4,.6]})


def test_comparison_translation_scale_rotation_and_wrap():
    ref = square(-20,-20)
    result = compare_corners(ref+[8,-3], ref)
    assert result['delta_to_reference_px'] == pytest.approx([-8,3])
    assert result['rms_px'] == pytest.approx(np.sqrt(73))
    assert result['current_scale_percent'] == pytest.approx(100)
    angle = np.deg2rad(12)
    rot = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    result = compare_corners((ref@rot.T)*1.2, ref)
    assert result['rotation_to_reference_image_deg'] == pytest.approx(-12)
    assert result['current_scale_percent'] == pytest.approx(120)
    def rotated(degrees):
        a=np.deg2rad(degrees)
        return ref@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    assert compare_corners(rotated(179), rotated(-179))['rotation_to_reference_image_deg'] == pytest.approx(2)


def test_stale_comparison_and_corners_cleared(tmp_path):
    t = make_tracker(tmp_path, False)
    feed(t, duplicate_frame())
    t.action('selection_roi', {'roi': [.12,.2,.34,.6]})
    feed(t, duplicate_frame())
    t.action('orientation_goal', {})
    feed(t, duplicate_frame())
    assert 'comparison' in t.snapshot()
    t.frame_time = time.monotonic()-2
    s = t.snapshot()
    assert 'comparison' not in s and 'corners' not in s
