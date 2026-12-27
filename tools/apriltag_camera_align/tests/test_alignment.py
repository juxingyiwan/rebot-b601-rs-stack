import json
import re
import time
import cv2
import numpy as np
import pytest
from pose import estimate, from_rpy, inverse, intrinsics, object_points, pose_error, rotation_degrees, rpy_degrees, transform, atomic_json
from apriltag_align_live import Tracker, parse_args, create_app
from calibration import Calibrator

K = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])
D = np.zeros(5)


def known_pose(rpy=(170, 5, 9), position=(.02, -.01, .4)):
    t = np.eye(4)
    t[:3, :3] = from_rpy(rpy)
    t[:3, 3] = position
    return t


def project(t_tag_camera):
    t = inverse(t_tag_camera)
    return cv2.projectPoints(object_points(.045), cv2.Rodrigues(t[:3, :3])[0], t[:3, 3], K, D)[0].reshape(4, 2)


def render_tag(t_tag_camera=None):
    pts = project(known_pose() if t_tag_camera is None else t_tag_camera)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 800)
    h = cv2.getPerspectiveTransform(np.array([[0, 0], [799, 0], [799, 799], [0, 799]], np.float32), pts.astype(np.float32))
    frame = cv2.warpPerspective(marker, h, (1280, 720), borderValue=255)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def make_tracker(tmp_path, calibrated=True):
    args = ['--camera', '/dev/test', '--data-dir', str(tmp_path), '--tag-size-mm', '45']
    if calibrated:
        path = tmp_path / 'intrinsics.json'
        atomic_json(path, dict(image_size=[1280, 720], camera_matrix=K.tolist(), dist_coeffs=D.tolist()))
        args += ['--calibration', str(path)]
    return Tracker(parse_args(args))


def feed(tracker, image, count=15):
    now = time.monotonic()
    for i in range(count):
        tracker.process(image.copy(), now - (count - 1 - i) * .05)
    tracker.frame_time = time.monotonic()


@pytest.mark.parametrize('rpy,position', [((160, 12, 9), (.02, -.03, .4)), ((180, 0, 0), (0, 0, .4)), ((145, -14, 30), (.04, .03, .5))])
def test_ippe_recovers_known_metric_pose_and_axes(rpy, position):
    truth = known_pose(rpy, position)
    found, quality, status = estimate(project(truth), .045, K, D)
    assert found is not None, (status, quality)
    result = inverse(found)
    assert np.linalg.norm(result[:3, 3] - truth[:3, 3]) < 1e-6
    assert rotation_degrees(result[:3, :3] @ truth[:3, :3].T) < .001
    assert np.allclose(found @ result, np.eye(4), atol=1e-9)


def test_rotation_wrap_and_translation_sign():
    a, b = known_pose((0, 0, 179)), known_pose((0, 0, -179))
    b[:3, 3] += [.01, -.02, .03]
    err = pose_error(a, b)
    assert err['rotation_deg'] == pytest.approx(2)
    assert err['translation_mm'] == pytest.approx([10, -20, 30])
    assert err['rotation_vector_tag_deg'] == pytest.approx([0, 0, 2])


def test_rpy_roundtrip():
    r = from_rpy([123, -24, 59])
    assert np.allclose(from_rpy(rpy_degrees(r)), r)


def test_size_scaling():
    pts = project(known_pose())
    a, _, _ = estimate(pts, .045, K, D)
    b, _, _ = estimate(pts, .09, K, D)
    assert np.allclose(a[:3, 3] * 2, b[:3, 3])


def test_small_marker_rejected():
    assert estimate(np.array([[10, 10], [20, 10], [20, 20], [10, 20]]), .045, K, D)[2] == 'TAG_TOO_SMALL'


def test_resolution_mismatch_rejected(tmp_path):
    path = tmp_path / 'k.json'
    atomic_json(path, dict(image_size=[640, 480], camera_matrix=K.tolist(), dist_coeffs=D.tolist()))
    with pytest.raises(ValueError, match='分辨率'):
        intrinsics(path, 1280, 720)


def test_fisheye_intrinsics_rejected(tmp_path):
    path = tmp_path / 'k.json'
    atomic_json(path, dict(image_size=[1280, 720], camera_model='fisheye', camera_matrix=K.tolist(), dist_coeffs=D.tolist()))
    with pytest.raises(ValueError, match='鱼眼'):
        intrinsics(path, 1280, 720)


def test_camera_switch_blocks_stale_capture(tmp_path):
    tracker = make_tracker(tmp_path)
    feed(tracker, render_tag())
    tracker.requested_source = '/dev/another-camera'
    for action in ('save', 'goal', 'capture', 'calibrate'):
        with pytest.raises(ValueError, match='切换'):
            tracker.action(action, {})


def test_known_camera_translation_breaks_match(tmp_path):
    tracker = make_tracker(tmp_path)
    feed(tracker, render_tag())
    tracker.action('goal', {})
    moved = known_pose()
    moved[0, 3] += .02
    feed(tracker, render_tag(moved))
    assert tracker.state['valid'] and tracker.state['stable'], tracker.state
    assert not tracker.state['matched']
    # A rasterized planar tag can have subpixel corner bias and uncertain tilt.
    # Test correction direction here; analytic projections test metric accuracy.
    assert tracker.state['error']['translation_mm'][0] < -5


def test_metric_target_save_load_export_and_loss(tmp_path):
    tracker = make_tracker(tmp_path)
    image = render_tag()
    feed(tracker, image)
    assert tracker.state['valid'], tracker.state
    assert tracker.state['stable'], tracker.state
    tracker.action('goal', {})
    feed(tracker, image)
    assert tracker.state['matched']
    assert tracker.state['error']['distance_mm'] < .01
    tracker.action('save', {})
    exported = json.loads(next((tmp_path / 'exports').glob('*.json')).read_text())
    assert np.allclose(np.array(exported['T_tag_camera']) @ np.array(exported['T_camera_tag']), np.eye(4))
    assert not exported['robot_base_calibrated']
    tracker.goal = None
    tracker.action('load', {})
    assert tracker.goal['kind'] == 'pose'
    feed(tracker, np.full_like(image, 255), 1)
    assert not tracker.state['valid'] and not tracker.state['matched']
    assert not tracker.history
    with pytest.raises(ValueError):
        tracker.action('save', {})


def test_image_only_target_never_claims_metric_match(tmp_path):
    tracker = make_tracker(tmp_path, False)
    feed(tracker, render_tag())
    assert tracker.state['stable'], tracker.state
    tracker.action('goal', {})
    feed(tracker, render_tag())
    assert tracker.state['image_matched']
    assert not tracker.state['matched']
    assert tracker.goal['kind'] == 'image'
    with pytest.raises(ValueError, match='内参'):
        tracker.action('save', {})


def test_duplicate_ids_rejected(tmp_path):
    tracker = make_tracker(tmp_path)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), 0, 160)
    image = np.full((720, 1280, 3), 255, np.uint8)
    for x in [200, 700]:
        image[200:360, x:x+160] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    feed(tracker, image, 1)
    assert tracker.state['status'] == 'DUPLICATE_ID'
    assert not tracker.state['valid']


def test_stale_frame_clears_numeric_state_and_blocks_actions(tmp_path):
    tracker = make_tracker(tmp_path)
    feed(tracker, render_tag())
    tracker.frame_time = time.monotonic() - 2
    state = tracker.snapshot()
    assert not state['valid']
    assert 'T_tag_camera' not in state
    with pytest.raises(ValueError):
        tracker.action('goal', {})


def test_goal_mismatch_rejected(tmp_path):
    tracker = make_tracker(tmp_path)
    feed(tracker, render_tag())
    tracker.action('goal', {})
    tracker.context['tag_size_mm'] = 50
    with pytest.raises(ValueError, match='不一致'):
        tracker.action('load', {})


def test_http_read_actions_and_csrf(tmp_path):
    tracker = make_tracker(tmp_path)
    app = create_app(tracker)
    client = app.test_client()
    html = client.get('/').data.decode()
    token = re.search("const token='([^']+)'", html)[1]
    assert client.get('/api/state').status_code == 200
    assert client.get('/frame.jpg').status_code == 503
    assert client.post('/api/action/goal', json={}).status_code == 403
    assert client.post('/api/action/goal', json={}, headers={'X-Action-Token':token}).status_code == 409
    assert client.post('/api/action/goal', json={}, headers={'X-Action-Token':token, 'Origin':'https://wrong.example'}).status_code == 403
    feed(tracker, render_tag())
    assert client.post('/api/action/goal', json={}, headers={'X-Action-Token':token}).status_code == 200


def test_charuco_board_detects_and_rejects_duplicate_capture(tmp_path):
    cal = Calibrator()
    board = cal.board.generateImage((600, 840), marginSize=0)
    raw = cv2.cvtColor(cv2.copyMakeBorder(board, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    assert cal.detect(raw.copy()) == 24
    cal.capture(raw, tmp_path)
    with pytest.raises(ValueError, match='太相似'):
        cal.capture(raw, tmp_path)
    with pytest.raises(ValueError, match='15'):
        cal.solve('/dev/test')


def test_charuco_synthetic_multiview_recovers_intrinsics():
    cal = Calibrator()
    board = cal.board.getChessboardCorners()
    rng = np.random.default_rng(42)
    for i in range(27):
        rv = np.array([(-1 if i % 2 else 1)*.25, (i % 3 - 1)*.25, (i % 5 - 2)*.06])
        rot = cv2.Rodrigues(rv)[0]
        z = .32 + (i % 3)*.13
        cx, cy = [260,640,1020][i % 3], [140,360,580][(i // 3) % 3]
        center_cam = np.array([(cx-640)*z/900, (cy-360)*z/900, z])
        tv = center_cam - rot @ board.mean(axis=0)
        points = cv2.projectPoints(board, rv, tv, K, D)[0].reshape(-1, 2)
        mask = (points[:,0]>10)&(points[:,0]<1270)&(points[:,1]>10)&(points[:,1]<710)
        if mask.sum()<8:
            continue
        cal.samples.append(dict(ids=np.arange(len(board))[mask], points=(points[mask]+rng.normal(0,.03,(mask.sum(),2))).astype(np.float32)))
    cal.image_size = (1280,720)
    result = cal.solve('/dev/test')
    fitted = np.array(result['camera_matrix'])
    assert abs(fitted[0,0]-900) < 3
    assert abs(fitted[1,1]-900) < 3
    assert result['rms_px'] < .1
