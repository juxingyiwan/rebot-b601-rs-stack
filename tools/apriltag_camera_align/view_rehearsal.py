#!/usr/bin/env python3
"""Restore the top-camera composition against an immutable photograph.

This is manual image alignment, never an automatic 3D calibration verdict.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import secrets
import signal
import threading
import time
from urllib.parse import urlparse
import zipfile
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file
from waitress import create_server
from apriltag_align_live import Tracker, parse_args, camera_key
from pose import atomic_json
from restoration import compatible_context

ROOT = Path(__file__).resolve().parent


class PhotoReference:
    def __init__(self, data_dir, identifier, camera):
        if not isinstance(identifier, str) or not re.fullmatch(r'view_[0-9]{8}_[0-9]{6}_[a-f0-9]{8}', identifier):
            raise ValueError('照片基准ID无效')
        self.identifier = identifier
        self.directory = Path(data_dir) / 'view_references' / 'baselines' / identifier
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        m = self.manifest
        if m.get('schema_version') != 1 or m.get('mode') != 'photo_reference' or m.get('id') != identifier:
            raise ValueError('照片基准格式无效')
        image_path = self.directory / 'reference.jpg'
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != m.get('image_sha256'):
            raise ValueError('基准照片校验失败，文件已改变')
        self.image = cv2.imread(str(image_path))
        if self.image is None or [self.image.shape[1], self.image.shape[0]] != m['context']['image_size']:
            raise ValueError('基准照片分辨率无效')
        if camera != m['context']['camera']:
            raise ValueError('当前相机不是建立基准的顶部相机')
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        self.edges = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0

    def check_context(self, context):
        if context is None or compatible_context(context) != self.manifest['context']:
            raise ValueError('实时相机、分辨率或内参与基准不一致')

    def render(self, current, mode='blend', alpha=.4, split=.5):
        if current.shape != self.image.shape:
            raise ValueError('实时图像分辨率与基准不一致')
        if not np.isfinite(alpha) or not 0 <= alpha <= 1 or not np.isfinite(split) or not 0 <= split <= 1:
            raise ValueError('叠加参数无效')
        if mode == 'blend':
            output = cv2.addWeighted(current, 1 - alpha, self.image, alpha, 0)
        elif mode == 'edges':
            output = current.copy()
            output[self.edges] = (255, 220, 0)
        elif mode == 'split':
            output = current.copy()
            x = int(split * output.shape[1])
            output[:, :x] = self.image[:, :x]
            cv2.line(output, (x, 0), (x, output.shape[0] - 1), (255, 220, 0), 2)
        elif mode == 'current':
            output = current.copy()
        else:
            raise ValueError('未知显示模式')
        return output

    def bundle(self):
        target = self.directory.parent.parent / 'bundles' / (self.identifier + '.zip')
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in ('manifest.json', 'reference.jpg'):
                archive.write(self.directory / name, self.identifier + '/' + name)
        return target


def create_app(tracker, reference):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 8192
    token = secrets.token_urlsafe(24)

    def read_current():
        with tracker.lock:
            state = tracker.snapshot()
            age = state['frame_age_s']
            bad = ('STARTING', 'OPENING_CAMERA', 'SWITCHING_CAMERA', 'CAMERA_UNAVAILABLE', 'CAMERA_READ_FAILED', 'CONFIG_ERROR', 'WORKER_FAILED', 'STALE')
            if tracker.stop.is_set() or tracker.requested_source != tracker.source or age is None or age > 1 or state['status'] in bad or tracker.raw is None:
                raise ValueError('没有新鲜的实时相机画面')
            reference.check_context(tracker.context)
            return tracker.raw.copy(), state

    @app.get('/')
    def index():
        return (ROOT / 'web' / 'rehearsal.html').read_text(encoding='utf-8').replace('__CSRF_TOKEN__', token)

    @app.get('/api/state')
    def state():
        with tracker.lock:
            s = tracker.snapshot()
            try:
                read_current()
                fresh, detail = True, ''
            except ValueError as e:
                fresh, detail = False, str(e)
            return jsonify(fresh=fresh, detail=detail, camera=s['camera'], image_size=s.get('context', {}).get('image_size') if s.get('context') else None,
                           fps=s['fps'], frame_age_s=s['frame_age_s'], baseline=reference.manifest,
                           tag_status=s['status'], detected_ids=s.get('detected_ids', []), calibrated=s['calibrated'],
                           automatic_match_available=False, scope='manual_photo_alignment')

    @app.get('/frame.jpg')
    def frame():
        try:
            current, _ = read_current()
            rendered = reference.render(current, request.args.get('mode', 'blend'), float(request.args.get('alpha', '.4')), float(request.args.get('split', '.5')))
            ok, encoded = cv2.imencode('.jpg', rendered, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise ValueError('实时画面编码失败')
            return Response(encoded.tobytes(), mimetype='image/jpeg', headers={'Cache-Control': 'no-store'})
        except (ValueError, cv2.error):
            return Response(status=503)

    @app.get('/reference.jpg')
    def reference_image():
        return send_file(reference.directory / 'reference.jpg', mimetype='image/jpeg', max_age=0)

    @app.get('/baseline.zip')
    def download_baseline():
        with tracker.lock:
            path = reference.bundle()
        return send_file(path, as_attachment=True)

    @app.post('/api/action/<action>')
    def action(action):
        if request.headers.get('X-Action-Token') != token:
            return jsonify(error='请刷新界面'), 403
        origin = request.headers.get('Origin')
        if origin and urlparse(origin).netloc != request.host:
            return jsonify(error='不接受跨站操作'), 403
        try:
            if action == 'quit':
                tracker.stop.set()
                return jsonify(message='正在退出演练服务并释放相机')
            if action != 'checkpoint':
                raise ValueError('未知操作')
            current, state = read_current()
            payload = request.get_json(silent=True) or {}
            notes = payload.get('notes', '')
            if not isinstance(notes, str) or len(notes) > 3000:
                raise ValueError('备注格式不正确或过长')
            identifier = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + secrets.token_hex(4)
            directory = tracker.data / 'view_references' / 'checkpoints' / identifier
            directory.mkdir(parents=True, exist_ok=False)
            if not cv2.imwrite(str(directory / 'current.jpg'), current):
                raise ValueError('检查点照片保存失败')
            manifest = dict(schema_version=1, id=identifier, created_at=datetime.now(timezone.utc).isoformat(), baseline_id=reference.identifier,
                            context=compatible_context(state['context']), notes=notes, verdict='not_evaluated',
                            scope='Manual review checkpoint, not an automated alignment verdict')
            atomic_json(directory / 'checkpoint.json', manifest)
            bundle = directory / ('checkpoint_' + identifier + '.zip')
            with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
                archive.write(directory / 'current.jpg', 'current.jpg')
                archive.write(directory / 'checkpoint.json', 'checkpoint.json')
                archive.write(reference.directory / 'reference.jpg', 'baseline.jpg')
                archive.write(reference.directory / 'manifest.json', 'baseline_manifest.json')
            return jsonify(message='已保存独立演练检查点，基准保持不变', download='/checkpoint/' + identifier + '.zip')
        except (ValueError, KeyError, OSError, cv2.error) as e:
            return jsonify(error=str(e)), 409

    @app.get('/checkpoint/<identifier>.zip')
    def checkpoint(identifier):
        if not re.fullmatch(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{8}', identifier):
            return Response(status=404)
        path = tracker.data / 'view_references' / 'checkpoints' / identifier / ('checkpoint_' + identifier + '.zip')
        if not path.is_file():
            return Response(status=404)
        return send_file(path, as_attachment=True)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--reference-id')
    extra, remaining = parser.parse_known_args()
    args = parse_args(remaining)
    tracker = Tracker(args)
    identifier = extra.reference_id
    if identifier is None:
        pointer = tracker.data / 'view_references' / ('active_' + camera_key(tracker.source) + '.json')
        identifier = json.loads(pointer.read_text())['id']
    reference = PhotoReference(tracker.data, identifier, tracker.source)
    cv2.setNumThreads(2)
    server = create_server(create_app(tracker, reference), host=args.host, port=args.port, threads=8)
    worker = threading.Thread(target=tracker.run, name='camera', daemon=True)
    http = threading.Thread(target=server.run, name='http', daemon=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: tracker.stop.set())
    worker.start(); http.start()
    bound_port = getattr(server, 'effective_port', args.port)
    print(f'Photo rehearsal: http://{args.host}:{bound_port} | reference={identifier}', flush=True)
    try:
        while not tracker.stop.wait(.5):
            if not worker.is_alive() or not http.is_alive():
                tracker.stop.set()
    finally:
        worker.join(timeout=5)
        server.close()


if __name__ == '__main__':
    main()
