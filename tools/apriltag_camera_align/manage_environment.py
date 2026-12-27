#!/usr/bin/env python3
"""Import a saved relocation bundle without overwriting an existing baseline."""
import argparse
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
from restoration import validate_id


def import_bundle(bundle, data_dir):
    root = Path(data_dir).resolve() / 'environment' / 'baselines'
    root.mkdir(parents=True, exist_ok=True)
    allowed = {'manifest.json', 'reference.jpg', 'environment_layout.json', 'camera_intrinsics.json'}
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or not 3 <= len(names) <= 4:
            raise ValueError('备份必须只包含一份完整基准，且不能有重复文件')
        identifiers = set()
        for info in archive.infolist():
            parts = PurePosixPath(info.filename).parts
            if '\\' in info.filename or len(parts) != 3 or parts[0] != 'baselines' or parts[2] not in allowed or info.file_size > 25_000_000:
                raise ValueError('备份文件路径或大小不合法')
            identifiers.add(validate_id(parts[1]))
        if len(identifiers) != 1:
            raise ValueError('每次只导入一个基准')
        identifier = identifiers.pop()
        dest = root / identifier
        if dest.exists():
            raise ValueError('此基准已存在，未覆盖')
        prefix = 'baselines/' + identifier + '/'
        if not {prefix + n for n in ('manifest.json', 'reference.jpg', 'environment_layout.json')} <= set(names):
            raise ValueError('缺少基准文件')
        manifest = json.loads(archive.read(prefix + 'manifest.json'))
        if manifest.get('id') != identifier or not manifest.get('ready_for_restore'):
            raise ValueError('不是可用的基准记录')
        with tempfile.TemporaryDirectory(dir=root, prefix='.import_') as tmp:
            temp = Path(tmp) / identifier
            temp.mkdir()
            for name in names:
                (temp / PurePosixPath(name).name).write_bytes(archive.read(name))
            temp.rename(dest)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle')
    parser.add_argument('--data-dir', default=str(Path(__file__).resolve().parent / 'data'))
    args = parser.parse_args()
    print(import_bundle(args.bundle, args.data_dir))
    print('已导入；启动相同相机、分辨率和内参后，在网页中选择并载入此记录。')
