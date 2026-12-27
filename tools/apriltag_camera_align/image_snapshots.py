"""Inspection-only image pairs. This module never reads or writes calibration goals."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import secrets
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED

import cv2

BEIJING = timezone(timedelta(hours=8))
SNAPSHOT_ID = re.compile(r'snapshot_\d{8}_\d{6}_\d{6}_[0-9a-f]{8}')
FILES = ('with_reference.png', 'raw.png', 'metadata.json', 'images.zip')


def save_images(data_dir, raw, annotated, metadata):
    if raw is None or annotated is None or raw.shape != annotated.shape:
        raise ValueError('当前图像尚未就绪，请等待新画面')
    saved_at = datetime.now(BEIJING)
    identifier = 'snapshot_' + saved_at.strftime('%Y%m%d_%H%M%S_%f') + '_' + secrets.token_hex(4)
    root = Path(data_dir) / 'snapshots'
    root.mkdir(parents=True, exist_ok=True)
    destination = root / identifier
    metadata = dict(metadata, schema_version=1, purpose='inspection_only', is_baseline=False,
                    saved_at=saved_at.isoformat(), image_size=[raw.shape[1], raw.shape[0]])
    # Publish the complete pair together; a failed write leaves no half-saved snapshot.
    with TemporaryDirectory(prefix='.pending-', dir=root) as temporary:
        staging = Path(temporary) / identifier
        staging.mkdir()
        for name, pixels in [('raw.png', raw), ('with_reference.png', annotated)]:
            ok, encoded = cv2.imencode('.png', pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not ok:
                raise ValueError('图像编码失败，本次未保存')
            (staging / name).write_bytes(encoded.tobytes())
        (staging / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        with ZipFile(staging / 'images.zip', 'w', compression=ZIP_STORED) as bundle:
            for name in FILES[:3]:
                bundle.write(staging / name, name)
        staging.rename(destination)
    prefix = '/snapshots/' + identifier + '/'
    has_reference = metadata.get('reference') is not None
    return dict(message='已保存同一帧的叠加图和原图，基准未修改' + ('' if has_reference else '；当前未载入参考框'),
                snapshot=dict(id=identifier, saved_at=metadata['saved_at'], directory=str(destination),
                              has_reference=has_reference, frame_number=metadata['frame_number'],
                              annotated=prefix + 'with_reference.png', raw=prefix + 'raw.png',
                              download=prefix + 'images.zip'))


def snapshot_file(data_dir, identifier, name):
    if not SNAPSHOT_ID.fullmatch(identifier) or name not in FILES:
        return None
    path = Path(data_dir) / 'snapshots' / identifier / name
    return path if path.is_file() else None
