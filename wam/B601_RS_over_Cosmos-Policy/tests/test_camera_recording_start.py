"""No devices: exercise frame boundary, numbering, and failed-init recording behavior."""
import json
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import numpy as np
from capture import CameraRecorder


class Hardware:
    def __init__(self):
        self.frames=queue.Queue();self.condition=threading.Condition();self.calls=0
    def read_images(self):
        with self.condition:
            self.calls+=1;self.condition.notify_all()
        value=self.frames.get(timeout=3)
        return [np.full((2,2,3),value,np.uint8)]*2,0.
    def wait_read(self,count):
        with self.condition:
            if not self.condition.wait_for(lambda:self.calls>=count,timeout=2):
                raise AssertionError('Camera worker failed to request frame')


class Writer:
    instances=[]
    def __init__(self,*args):self.frames=[];self.closed=False;self.instances.append(self)
    def isOpened(self):return True
    def write(self,image):self.frames.append(int(image[0,0,0]))
    def release(self):self.closed=True


class CameraRecordingTests(unittest.TestCase):
    def setUp(self):
        Writer.instances=[]
        self.temp=tempfile.TemporaryDirectory();self.output=Path(self.temp.name)
        self.patch=patch('capture.cv2.VideoWriter',Writer);self.patch.start()
        self.hardware=Hardware();self.camera=None
    def tearDown(self):
        if self.camera:
            self.camera.stop.set();self.hardware.frames.put(99);self.camera.close()
        self.patch.stop();self.temp.cleanup()
    def test_deferred_start_excludes_inflight_frame_and_starts_at_zero(self):
        self.camera=CameraRecorder(self.hardware,self.output,record_immediately=False)
        self.hardware.wait_read(1);self.hardware.frames.put(1);self.hardware.wait_read(2)
        self.assertFalse(self.camera.snapshot()[1]['recorded'])
        self.assertEqual(Writer.instances,[])
        self.assertFalse((self.output/'camera_timestamps.jsonl').exists())
        boundary=self.camera.start_recording()
        self.assertEqual(boundary,self.camera.start_recording())
        self.hardware.frames.put(2);self.hardware.wait_read(3)
        self.assertEqual(Writer.instances,[])  # Frame 2 acquisition began before boundary.
        self.hardware.frames.put(3);self.hardware.wait_read(4)
        self.camera.video_queue.join()
        images,meta=self.camera.snapshot()
        self.assertTrue(meta['recorded']);self.assertEqual(meta['index'],0)
        self.assertGreaterEqual(meta['captured_monotonic']-meta['receive_duration'],boundary)
        time.sleep(.04)
        self.camera.stop_recording();self.camera.stop.set();self.hardware.frames.put(99);self.camera.close();self.camera=None
        for writer in Writer.instances:
            self.assertEqual(writer.frames[0],0)
            self.assertEqual(writer.frames[-1],3)
            self.assertTrue(set(writer.frames).issubset({0,3}))
        rows=[json.loads(line) for line in (self.output/'camera_timestamps.jsonl').read_text().splitlines()]
        self.assertEqual([row['index'] for row in rows],list(range(len(rows))))
        self.assertTrue(rows[0]['missing_source'])
    def test_close_before_initialization_completes_creates_no_video(self):
        self.camera=CameraRecorder(self.hardware,self.output,record_immediately=False)
        self.hardware.wait_read(1);self.hardware.frames.put(1);self.hardware.wait_read(2)
        self.camera.stop.set();self.hardware.frames.put(2);self.camera.close()
        self.assertEqual(Writer.instances,[])
        self.assertFalse((self.output/'camera_timestamps.jsonl').exists())
    def test_normal_mode_starts_recording_immediately(self):
        self.camera=CameraRecorder(self.hardware,self.output)
        self.hardware.wait_read(1);self.hardware.frames.put(1);self.hardware.wait_read(2)
        self.camera.video_queue.join()
        self.assertEqual(self.camera.snapshot()[1]['index'],0)
        time.sleep(.04)
        self.camera.stop_recording();self.camera.stop.set();self.hardware.frames.put(99);self.camera.close();self.camera=None
        for writer in Writer.instances:
            self.assertEqual(writer.frames[0],0)
            self.assertEqual(writer.frames[-1],1)


if __name__=='__main__':unittest.main()
