"""Shared real-robot demo contract. Finalization runs only after hardware cleanup."""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys

PROTOCOL = {
    'schema': 'robot_demo_v1',
    'default_duration_s': 50,
    'duration_clock': 'host_monotonic_including_inference_and_pause',
    'duration_upper_limit': None,
    'start': 'policy_ready_after_home_and_optional_robot_init',
    'stop': 'deadline_or_operator_or_fault_before_shutdown_home',
    'video_fps': 30,
    'video_clock': 'camera_timestamp_on_shared_host_monotonic_grid',
    'initial_missing_image': 'black_frame_explicitly_marked_in_timestamps',
    'gap_policy': 'hold_previous_real_frame_with_duplicate_mapping',
    'camera_fault': 'stop_and_home_without_policy_resume',
    'overview_required_when_enabled': True,
    'overview_health_timeout_s': 1.,
    'operator_labels': {'s': 'success', 'f': 'failure'},
    'timeout_is_task_failure': False,
}


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def snapshot_environment(output, robot, camera_devices):
    output = Path(output)
    result = dict(protocol=PROTOCOL, python=sys.version, platform=platform.platform(),
                  camera_devices=camera_devices, versions={}, driver_sha256={})
    for name in ('numpy', 'opencv-python', 'av', 'motorbridge', 'lerobot', 'rerun-sdk'):
        try: result['versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    spec = importlib.util.find_spec('lerobot_robot_seeed_b601')
    if spec and spec.origin:
        for path in Path(spec.origin).parent.glob('*.py'):
            result['driver_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    calibration = getattr(robot, 'calibration_fpath', None)
    if calibration and Path(calibration).is_file():
        data = Path(calibration).read_bytes()
        (output/'calibration.json').write_bytes(data)
        result['calibration'] = dict(source=str(calibration), sha256=hashlib.sha256(data).hexdigest())
    write_json(output/'demo_environment.json', result)
    return result


def _trim_video(path, count):
    """Trim a possible asynchronous stop race; retain the original as evidence."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    tmp = path.with_name(path.stem + '.trim.avi')
    writer = None
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok: raise OSError(f'{path.name}: truncated video at frame {i}')
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'MJPG'), 30,
                                         (frame.shape[1], frame.shape[0]))
                if not writer.isOpened(): raise OSError('Cannot finalize demo video')
            writer.write(frame)
    finally:
        cap.release()
        if writer: writer.release()
    path.rename(path.with_name(path.stem + '.uncut.avi'))
    tmp.replace(path)


def finalize_demo(output, report, window, camera_files, *, enabled=True):
    """Give task label, termination, homing and recording separate identities."""
    output = Path(output)
    stop_outcome = report.get('stop_outcome', report.get('outcome'))
    label = report.get('operator_label') or (stop_outcome if stop_outcome in ('success', 'failure') else None)
    shutdown = report.get('shutdown', {})
    reset = report.get('auto_reset', {})
    shutdown_ok = reset.get('ok') if reset else (shutdown.get('homing') == 'completed' if shutdown else None)
    reason = report.get('stop_reason') or stop_outcome
    reason = {'time_limit':'duration_limit', 'duration_s':'duration_limit', 'success':'operator_label', 'failure':'operator_label'}.get(reason,reason)
    result = dict(protocol=PROTOCOL, recording_window=window,
                  run_type=report.get('run_type', 'policy_episode'),
                  task_success={'success': True, 'failure': False}.get(label),
                  operator_label=label, termination_reason=reason,
                  stop_outcome=stop_outcome, shutdown_ok=shutdown_ok,
                  camera_files=camera_files, media_valid=False, errors=[], videos={})
    errors = result['errors']
    if not enabled:
        result['status'] = 'recording_disabled'
    elif not window or window.get('stop_monotonic') is None:
        result['status'] = 'not_started'
        errors.append('No completed recording window')
    else:
        start, end = window['start_monotonic'], window['stop_monotonic']
        count = math.ceil(max(0., end-start)*30-1e-6)
        result.update(status='validated', expected_frames=count, duration_s=max(0., end-start))
        if count <= 0: errors.append('Empty demo window')
        import cv2
        for name, filename in camera_files.items():
            path = output/filename
            if not path.is_file():
                errors.append(f'Missing {filename}')
                continue
            cap = cv2.VideoCapture(str(path))
            actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
            ok, _ = cap.read(); cap.release()
            if actual > count > 0 and abs(fps-30) < .01:
                _trim_video(path, count)
                result.setdefault('trimmed_after_stop', []).append(filename)
                actual = count
            result['videos'][name] = dict(path=filename, frames=actual, fps=fps, first_frame_decodes=ok)
            if actual != count or abs(fps-30) > .01 or not ok:
                errors.append(f'{filename}: expected {count} frames at 30 fps, got {actual} at {fps}')
        # Canonical frame maps use the same [t0,t1) window as the playable videos.
        primary_maps = [name for name in ('camera_timestamps.jsonl', 'video_timestamps.jsonl')
                        if (output/name).is_file()]
        if not primary_maps: errors.append('Missing primary video frame map')
        for name in (*primary_maps, 'overview_timestamps.jsonl'):
            path = output/name
            if not path.is_file():
                errors.append(f'Missing {name}')
            else:
                rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
                kept = [r for r in rows if 0 <= r.get('index', -1) < count]
                if len(kept) != len(rows):
                    path.rename(path.with_name(path.stem+'.uncut.jsonl'))
                    path.write_text(''.join(json.dumps(r)+'\n' for r in kept), encoding='utf-8')
                if len(kept) != count: errors.append(f'{name}: incomplete frame map')
                if any(r['index'] != i or abs(r['presentation_monotonic']-(start+i/30)) > 1e-6
                       for i,r in enumerate(kept)):
                    errors.append(f'{name}: inconsistent video timeline')
        for name in ('overview_source.mkv', 'overview_capture_timestamps.jsonl'):
            if not (output/name).is_file() or (output/name).stat().st_size == 0:
                errors.append(f'Missing or empty {name}')
        overview = report.get('recording_camera', {})
        if overview.get('status') != 'saved' or overview.get('error'):
            errors.append('Overview recording did not finish successfully')
        source = overview.get('source_video', {})
        if not source.get('all_received_frames_saved') or source.get('recording_queue_drops', 0):
            errors.append('Overview source archive incomplete')
        if (report.get('rollout_media', {}).get('error') or report.get('primary_recording', {}).get('error')
                or report.get('logging', {}).get('error') or report.get('log_error')):
            errors.append('Primary media or log failure')
        result['media_valid'] = not errors
        if errors: result['status'] = 'invalid'
    report['demo'] = result
    write_json(output/'demo.json', result)
    return result
