import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

import apriltag_align_live as live
import image_snapshots
from test_pair_image_reference import pair_tracker, render_pair, synthetic_detection, REFERENCE


def publish(tracker, pixels):
    with tracker.lock:
        output = tracker.process(pixels.copy(), time.monotonic())
        tracker.publish_frame(output)
    return output


def client_for(tracker):
    client = live.create_app(tracker).test_client()
    html = client.get('/').get_data(as_text=True)
    token = re.search(r"const token='([^']+)'", html).group(1)
    return client, {'X-Action-Token': token}


def test_pair_contains_exact_raw_and_overlay_from_same_frame_without_changing_goals(tmp_path):
    t = pair_tracker(tmp_path)
    synthetic_detection(t, REFERENCE)
    t.action('pair_goal', {})
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    original_goal = json.loads(json.dumps(t.goal))
    pixels = render_pair()
    pixels[10:30, 10:30] = [20, 55, 220]
    annotated = publish(t, pixels)
    # Change mutable working state: exports must still come from the committed frame.
    t.raw = np.zeros_like(pixels)
    result = t.action('save_images', {})['snapshot']
    folder = Path(result['directory'])
    raw = cv2.imread(str(folder / 'raw.png'))
    overlay = cv2.imread(str(folder / 'with_reference.png'))
    assert np.array_equal(raw, pixels)
    assert np.array_equal(overlay, annotated)
    assert not np.array_equal(raw, overlay)
    assert np.array_equal(raw[10:30, 10:30], overlay[10:30, 10:30])
    meta = json.loads((folder / 'metadata.json').read_text())
    assert meta['is_baseline'] is False and meta['purpose'] == 'inspection_only'
    assert meta['reference'] == original_goal == t.goal
    assert meta['frame_number'] == result['frame_number'] == t.frame_number
    assert meta['image_size'] == [1280, 720] and meta['saved_at'].endswith('+08:00')
    for path, content in before.items():
        assert (tmp_path / path).read_bytes() == content
    assert not (tmp_path / 'goals' / 'history').exists()
    with ZipFile(folder / 'images.zip') as bundle:
        assert set(bundle.namelist()) == {'raw.png', 'with_reference.png', 'metadata.json'}
        for name in bundle.namelist():
            assert bundle.read(name) == (folder / name).read_bytes()
    second = t.action('save_images', {})['snapshot']
    assert second['id'] != result['id'] and (folder / 'raw.png').exists()


def test_missing_detections_keep_reference_and_allow_inspection_capture(tmp_path):
    t = pair_tracker(tmp_path)
    blank = np.full((720, 1280, 3), 230, np.uint8)
    publish(t, blank)
    t.action('pair_manual_goal', {'corners': REFERENCE.tolist(), 'image_size': [1280, 720]})
    saved = t.goal_path().read_bytes()
    annotated = publish(t, blank)
    assert not t.state['valid']
    result = t.action('save_images', {})['snapshot']
    assert result['has_reference']
    assert not np.array_equal(annotated, blank)  # Fixed REF boxes survive lost tags.
    assert t.goal_path().read_bytes() == saved


def test_no_reference_is_reported_and_never_created(tmp_path):
    t = pair_tracker(tmp_path)
    publish(t, np.full((720, 1280, 3), 220, np.uint8))
    result = t.action('save_images', {})
    assert not result['snapshot']['has_reference'] and '未载入参考框' in result['message']
    assert not t.goal_path().exists() and t.goal is None


@pytest.mark.parametrize('condition', ['paused', 'stale', 'switching', 'read_failed', 'reset', 'config_error'])
def test_unavailable_frame_rejected_without_opening_camera(tmp_path, monkeypatch, condition):
    t = pair_tracker(tmp_path)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *a, **k: pytest.fail('Must not open the camera'))
    publish(t, render_pair())
    if condition == 'paused':
        t.action('camera_stop', {})
    elif condition == 'stale':
        t.frame_time = time.monotonic() - 2
    elif condition == 'switching':
        t.requested_source = 'another-camera'
    elif condition == 'read_failed':
        t.invalidate('CAMERA_READ_FAILED')
    elif condition == 'reset':
        t.reset()
    else:
        t.invalidate('CONFIG_ERROR')
        t.publish_frame(render_pair())
    with pytest.raises(ValueError):
        t.action('save_images', {})
    assert not (tmp_path / 'snapshots').exists()


def test_failure_publishes_neither_image_and_preserves_reference(tmp_path, monkeypatch):
    t = pair_tracker(tmp_path)
    synthetic_detection(t, REFERENCE)
    t.action('pair_goal', {})
    before = t.goal_path().read_bytes()
    publish(t, render_pair())
    original = Path.write_bytes

    def fail_overlay(path, content):
        if path.name == 'with_reference.png':
            raise OSError('disk full')
        return original(path, content)

    monkeypatch.setattr(Path, 'write_bytes', fail_overlay)
    with pytest.raises(OSError, match='disk full'):
        t.action('save_images', {})
    assert list((tmp_path / 'snapshots').iterdir()) == []
    assert t.goal_path().read_bytes() == before


def test_new_frame_during_save_cannot_mix_the_two_images(tmp_path, monkeypatch):
    t = pair_tracker(tmp_path)
    first = render_pair()
    annotated = publish(t, first)
    number = t.frame_number
    save = live.save_images

    def next_frame_before_write(data_dir, raw, overlay, meta):
        publish(t, np.zeros_like(first))
        assert meta['frame_number'] == number
        assert np.array_equal(raw, first) and np.array_equal(overlay, annotated)
        return save(data_dir, raw, overlay, meta)

    monkeypatch.setattr(live, 'save_images', next_frame_before_write)
    assert t.action('save_images', {})['snapshot']['frame_number'] == number


def test_action_and_download_routes_do_not_change_camera_or_goals(tmp_path):
    t = pair_tracker(tmp_path)
    publish(t, render_pair())
    client, headers = client_for(t)
    assert client.post('/api/action/save_images', json={}).status_code == 403
    assert client.post('/api/action/save_images', json={}, headers={**headers, 'Origin': 'http://evil.test'}).status_code == 403
    response = client.post('/api/action/save_images', json={}, headers=headers)
    assert response.status_code == 200
    result = response.json['snapshot']
    t.action('camera_stop', {})
    for field in ('raw', 'annotated', 'download'):
        download = client.get(result[field])
        assert download.status_code == 200 and 'attachment;' in download.headers['Content-Disposition']
    assert not t.capture_enabled.is_set()
    assert client.post('/api/action/save_images', json={}, headers=headers).status_code == 409
    assert client.get('/snapshots/' + result['id'] + '/../../goals/other.json').status_code == 404
    assert image_snapshots.snapshot_file(tmp_path, '../goals', 'raw.png') is None
    assert image_snapshots.snapshot_file(tmp_path, result['id'], '../metadata.json') is None
    assert not t.goal_path().exists()
