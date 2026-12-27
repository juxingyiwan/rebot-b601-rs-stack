import json
from pathlib import Path
import re
import time
import pytest
from test_alignment import make_tracker,feed,render_tag
from reference_history import correct_image_reference_size


@pytest.mark.parametrize('calibrated',[False,True])
def test_update_archives_exact_previous_default_with_beijing_timestamps(tmp_path,calibrated):
    tracker=make_tracker(tmp_path,calibrated)
    feed(tracker,render_tag())
    first=tracker.action('orientation_goal',{})
    assert first['backup'] is None
    path=tracker.goal_path()
    history=path.parent/'history'/path.stem
    assert not history.exists()
    # Existing goal may use UTC; the archive filename is labelled Beijing time.
    original=json.loads(path.read_bytes())
    original['created_at']='2026-10-26T07:59:14.068373+00:00'
    path.write_text(json.dumps(original,ensure_ascii=False,indent=4),encoding='utf-8')
    previous=path.read_bytes()
    second=tracker.action('orientation_goal',{})
    archive=Path(second['backup']['file'])
    assert archive.parent==history
    assert re.fullmatch(r'\d{8}_\d{6}_\d{6}_CST8__from_20261026_155914_068373__[0-9a-f]{8}\.json',archive.name)
    assert archive.read_bytes()==previous
    assert second['backup']['archived_at'].endswith('+08:00')
    assert json.loads(path.read_bytes())==tracker.goal
    assert path.read_bytes()!=previous
    current=path.read_bytes()
    third=tracker.action('orientation_goal',{})
    assert third['backup']['file']!=str(archive)
    assert Path(third['backup']['file']).read_bytes()==current
    assert archive.read_bytes()==previous
    assert len(list(history.glob('*.json')))==2


def test_backup_failure_preserves_disk_and_active_reference(tmp_path):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag());tracker.action('orientation_goal',{})
    path=tracker.goal_path();previous=path.read_bytes();active=tracker.goal
    (path.parent/'history').write_text('not a directory')
    with pytest.raises(OSError):tracker.action('orientation_goal',{})
    assert path.read_bytes()==previous
    assert tracker.goal is active


def test_default_write_failure_preserves_old_reference_and_backup(tmp_path,monkeypatch):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag());tracker.action('orientation_goal',{})
    path=tracker.goal_path();previous=path.read_bytes();active=tracker.goal
    def fail(*args):raise OSError('simulated write failure')
    monkeypatch.setattr('reference_history.atomic_json',fail)
    with pytest.raises(OSError):tracker.action('orientation_goal',{})
    assert path.read_bytes()==previous
    assert tracker.goal is active
    backups=list((path.parent/'history'/path.stem).glob('*.json'))
    assert len(backups)==1 and backups[0].read_bytes()==previous


def test_stale_frame_does_not_update_or_archive_reference(tmp_path):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag());tracker.action('orientation_goal',{})
    path=tracker.goal_path();previous=path.read_bytes()
    tracker.frame_time=time.monotonic()-2
    with pytest.raises(ValueError):tracker.action('orientation_goal',{})
    assert path.read_bytes()==previous
    assert not (path.parent/'history').exists()


def test_size_metadata_correction_preserves_pixels_timestamp_and_old_bytes(tmp_path):
    tracker=make_tracker(tmp_path,False)
    feed(tracker,render_tag());tracker.action('orientation_goal',{})
    path=tracker.goal_path();old_bytes=path.read_bytes();original=json.loads(old_bytes)
    backup=correct_image_reference_size(path,30)
    updated=json.loads(path.read_bytes())
    assert Path(backup['file']).read_bytes()==old_bytes
    assert updated['context']['tag_size_mm']==30
    assert updated['corners']==original['corners']
    assert updated['created_at']==original['created_at']
    assert 'T_tag_camera' not in updated
    assert correct_image_reference_size(path,30) is None
    assert len(list((path.parent/'history'/path.stem).glob('*.json')))==1
    tracker.args.tag_size_mm=30;tracker.camera_model=None
    feed(tracker,render_tag())
    assert tracker.goal['context']['tag_size_mm']==30 and tracker.state['image_matched']


def test_size_correction_rejects_metric_pose(tmp_path):
    tracker=make_tracker(tmp_path,True)
    feed(tracker,render_tag());tracker.action('orientation_goal',{})
    path=tracker.goal_path();previous=path.read_bytes()
    with pytest.raises(ValueError,match='公制'):
        correct_image_reference_size(path,30)
    assert path.read_bytes()==previous
