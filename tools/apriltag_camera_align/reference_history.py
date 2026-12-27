"""Archive the previous default reference before replacing it."""
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import secrets
from pose import atomic_json

BEIJING = timezone(timedelta(hours=8))


def save_with_history(path, goal):
    path = Path(path)
    # Reject unserializable new data before touching any saved reference.
    json.dumps(goal, ensure_ascii=False, allow_nan=False)
    backup = None
    if path.exists():
        previous = path.read_bytes()
        now = datetime.now(BEIJING)
        original_stamp = 'unknown'
        try:
            original = json.loads(previous)
            created = datetime.fromisoformat(original['created_at'])
            if created.tzinfo is not None:
                original_stamp = created.astimezone(BEIJING).strftime('%Y%m%d_%H%M%S_%f')
        except (ValueError, KeyError, TypeError):
            pass
        history = path.parent / 'history' / path.stem
        history.mkdir(parents=True, exist_ok=True)
        name = now.strftime('%Y%m%d_%H%M%S_%f') + '_CST8__from_' + original_stamp + '__' + secrets.token_hex(4) + '.json'
        archive = history / name
        # Keep exact old bytes, and never overwrite another history entry.
        # Failure here leaves the current default untouched.
        with archive.open('xb') as stream:
            stream.write(previous)
            stream.flush()
            os.fsync(stream.fileno())
        if archive.read_bytes() != previous:
            raise OSError('旧参考备份校验失败，未更新默认参考')
        backup = dict(file=str(archive), archived_at=now.isoformat(), timezone='Asia/Shanghai')
    atomic_json(path, goal)
    return backup


def correct_image_reference_size(path, size_mm):
    """Correct metadata only; preserve captured pixels and archive old bytes."""
    if not math.isfinite(size_mm) or size_mm <= 0:
        raise ValueError('码尺寸必须为正')
    path = Path(path)
    goal = json.loads(path.read_text(encoding='utf-8'))
    if goal.get('kind') != 'image' or goal.get('context', {}).get('calibrated') or 'T_tag_camera' in goal or 'T_camera_tag' in goal:
        raise ValueError('只能修正图像参考的尺寸元数据；公制姿态须重新记录')
    previous = goal['context']['tag_size_mm']
    if previous == size_mm:
        return None
    goal['context']['tag_size_mm'] = size_mm
    goal.setdefault('metadata_corrections', []).append(dict(field='context.tag_size_mm', previous=previous,
        value=size_mm, corrected_at=datetime.now(BEIJING).isoformat(), reason='用户实测尺寸；原始角点与采集时间保持不变'))
    return save_with_history(path, goal)
