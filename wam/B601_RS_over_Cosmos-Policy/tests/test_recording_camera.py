"""Recording-only isolation, start boundary, failure reporting and video finalization."""
import io
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest
import sys
from types import SimpleNamespace as N
from unittest.mock import patch

import cv2
import numpy as np
import recording_camera as rc


class RecordingCameraTests(unittest.TestCase):
    def test_policy_device_alias_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'different'):
            rc.validate_options({'enabled':True,'device':'/dev/../dev/null'}, ['/dev/null'])
        self.assertFalse(rc.validate_options({})['enabled'])
        for bad in [{'enabled':'true'}, {'fps':0}, {'fps':31}, {'width':True},
                    {'enabled':True,'device':'relative'}, {'camera_names':['front','side','overview']}]:
            with self.assertRaises(ValueError):rc.validate_options(bad)

    def test_required_spawn_failure_blocks_control(self):
        with tempfile.TemporaryDirectory() as d, patch.object(rc.subprocess,'Popen',side_effect=OSError('injected')):
            camera=rc.RecordingCamera(rc.DEFAULTS,d)
            with self.assertRaises(RuntimeError):camera.start()
            result=camera.close()
            self.assertEqual(result['status'],'failed')
            self.assertIn('injected',result['error'])
            self.assertFalse(result['control_dependency'])
            self.assertEqual(camera.close(),result)

    def test_preview_pipe_is_nonblocking_and_failure_is_reported(self):
        class Process:
            stdin=type('Pipe',(),{'fileno':lambda s:123,'close':lambda s:None})()
            returncode=1
            def wait(self,timeout):return 1
        with tempfile.TemporaryDirectory() as d, patch.object(rc.subprocess,'Popen',return_value=Process()), \
             patch.object(rc.os,'set_blocking') as blocking, patch.object(rc.os,'write',side_effect=BrokenPipeError('gone')):
            camera=rc.RecordingCamera(rc.DEFAULTS,d,save_video=False)
            blocking.assert_any_call(123,False)
            camera.start();camera.start()
            self.assertTrue(camera.started)
            self.assertEqual(camera.close()['status'],'failed')

    def test_capture_error_survives_broken_pipe_during_cleanup(self):
        class Process:
            stdin=type('Pipe',(),{'fileno':lambda s:123,'close':lambda s:None})()
            returncode=1
            def wait(self,timeout):return 1
        with tempfile.TemporaryDirectory() as d, patch.object(rc.subprocess,'Popen',return_value=Process()), \
             patch.object(rc.os,'set_blocking'), patch.object(rc.os,'write',side_effect=BrokenPipeError('gone')):
            camera=rc.RecordingCamera(rc.DEFAULTS,d,save_video=False)
            (Path(d)/'overview.json').write_text(json.dumps({'status':'failed','error':'Original capture failure'}))
            camera.start()
            result=camera.close()
            self.assertEqual(result['error'],'Original capture failure')
            self.assertIn('Recorder communication',result['parent_error'])
            self.assertEqual(json.loads((Path(d)/'overview.json').read_text())['error'],result['error'])

    def run_synthetic(self, mode):
        display_calls=[]
        class Stream:
            def __init__(self,*args,**kwargs):display_calls.append(('stream',args,kwargs))
            def connect_grpc(self,url):display_calls.append(('connect',url))
            def log(self,*args,**kwargs):
                if mode=='display_failed':raise RuntimeError('injected viewer failure')
                display_calls.append(('image',args[0]))
            def flush(self,**kwargs):pass
            def disconnect(self):pass
        display=dict(application_id='test-app',recording_id='same-run',url='rerun+http://127.0.0.1:9878/proxy') if mode in ('live','display_failed') else None
        class Capture:
            count=0
            released=False
            def __init__(self,*args):pass
            def isOpened(self):return mode!='missing'
            def set(self,*args):return True
            stamp=0.0
            def get(self,key):
                return {cv2.CAP_PROP_FOURCC:cv2.VideoWriter_fourcc(*'MJPG'),
                        cv2.CAP_PROP_FRAME_WIDTH:1280,cv2.CAP_PROP_FRAME_HEIGHT:720,
                        cv2.CAP_PROP_FPS:30,cv2.CAP_PROP_BUFFERSIZE:2,
                        cv2.CAP_PROP_POS_MSEC:self.stamp*1000}[key]
            def read(self):
                time.sleep(.01)
                Capture.count+=1
                self.stamp=time.monotonic()
                ok,jpeg=cv2.imencode(".jpg",np.full((48,64,3),Capture.count%255,np.uint8))
                return ok,jpeg.reshape(1,-1)
            def release(self):Capture.released=True
        with tempfile.TemporaryDirectory() as d:
            commands=queue.Queue();results=[]
            with patch.object(cv2,'VideoCapture',Capture),patch.object(rc.os,'nice'), \
                 patch.dict(sys.modules,{'rerun':N(RecordingStream=Stream,Image=lambda rgb:rgb)}):
                worker=threading.Thread(target=lambda:results.append(rc.run_worker(rc.DEFAULTS,d,iter(commands.get,None),save_video=mode!='live',display=display)))
                worker.start()
                try:
                    deadline=time.monotonic()+3
                    while Capture.count<5 and worker.is_alive() and time.monotonic()<deadline:time.sleep(.01)
                    self.assertFalse((Path(d)/'overview.avi').exists())
                    if mode in ('record','display_failed'):
                        boundary=time.monotonic();commands.put(f'start {boundary}\n')
                        timestamps=Path(d)/'overview_timestamps.jsonl'
                        while time.monotonic()<deadline:
                            if timestamps.exists() and len(timestamps.read_text().splitlines())>=3:break
                            time.sleep(.01)
                    if mode=='live':time.sleep(.2)
                    commands.put('stop\n')
                    worker.join(timeout=3)
                    self.assertFalse(worker.is_alive())
                    result=results[0]
                    self.assertTrue(Capture.released)
                    if mode in ('record','display_failed'):
                        self.assertEqual(result['status'],'saved')
                        rows=[json.loads(l) for l in timestamps.read_text().splitlines()]
                        self.assertGreaterEqual(len(rows),3)
                        self.assertTrue(all(row['capture_started_monotonic']>=boundary for row in rows if not row.get('missing_source')))
                        self.assertEqual([r['index'] for r in rows],list(range(len(rows))))
                        # The encoder is real even though capture uses synthetic frames.
                        self.assertGreater((Path(d)/'overview.avi').stat().st_size,5000)
                        self.assertTrue((Path(d)/'overview_source.mkv').exists())
                        self.assertTrue(result['source_video']['all_received_frames_saved'])
                        self.assertEqual(result['timing']['clock'],'frame_monotonic')
                        if mode=='display_failed':self.assertIn('injected viewer failure',result['display_error'])
                    else:
                        self.assertFalse((Path(d)/'overview.avi').exists())
                        self.assertEqual(result['status'],'failed' if mode=='missing' else 'not_started')
                    if mode=='live':
                        self.assertGreater(result['display_frames'],0)
                        self.assertIn(('image','recording/overview'),display_calls)
                        self.assertEqual(display_calls[0][2]['recording_id'],'same-run')
                finally:
                    commands.put('stop\n');commands.put(None);worker.join(timeout=3)

    def test_real_encoder_writes_only_post_start_frames(self):self.run_synthetic('record')
    def test_failed_init_before_gate_opens_has_no_video(self):self.run_synthetic('cancel')
    def test_missing_optional_device_is_reported(self):self.run_synthetic('missing')
    def test_display_only_preview_works_before_record_gate(self):self.run_synthetic('live')
    def test_viewer_failure_does_not_abort_video(self):self.run_synthetic('display_failed')


if __name__=='__main__':unittest.main()
