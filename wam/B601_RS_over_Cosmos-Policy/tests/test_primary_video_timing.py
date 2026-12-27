"""Primary Cosmos recording preserves time without changing acquisition entries."""
import json
import queue
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from capture import CameraRecorder


class PrimaryVideoTimingTests(unittest.TestCase):
    def test_primary_encoder_preserves_gap_and_source_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            recorder=CameraRecorder.__new__(CameraRecorder)
            recorder.output=Path(d);recorder.error=None;recorder.video_queue=queue.Queue()
            for i,t in enumerate([100,100.05,100.4]):
                image=np.full((480,640,3),i*80,np.uint8)
                recorder.video_queue.put(([image,image],dict(index=i,capture_index=i,captured_monotonic=t,recorded=True)))
            recorder.video_queue.put(None);recorder._write_video();self.assertIsNone(recorder.error)
            mapping=[json.loads(l) for l in (Path(d)/'camera_timestamps.jsonl').read_text().splitlines()]
            self.assertEqual([m['source_index'] for m in mapping],[0,0]+[1]*10+[2])
            self.assertEqual(len((Path(d)/'camera_capture_timestamps.jsonl').read_text().splitlines()),3)
            for name in ('top','wrist'):
                cap=cv2.VideoCapture(str(Path(d)/(name+'.avi')));values=[]
                self.assertEqual(cap.get(cv2.CAP_PROP_FPS),30)
                while True:
                    ok,frame=cap.read()
                    if not ok:break
                    values.append(frame.mean())
                cap.release();self.assertEqual(len(values),13)
                for value,m in zip(values,mapping):self.assertLess(abs(value-m['source_index']*80),2)
            timing=json.loads((Path(d)/'camera_video_timing.json').read_text())
            self.assertEqual(timing['frames_written'],13)


if __name__=='__main__':unittest.main()
