import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import recording_camera as rc
from demo_protocol import finalize_demo


class DemoProtocolTests(unittest.TestCase):
    def test_three_views_have_identical_grid_with_different_capture_times(self):
        outputs = []
        for times in ([100.01,100.06,100.12], [100.02,100.07,100.15], [100.04,100.09,100.14]):
            rows = []
            r = rc.TimestampResampler(30, lambda image, source, mapping: rows.append(mapping),
                                      clock_key='t', start_time=100.)
            for t in times: r.push(np.ones((4,4,3),np.uint8), {'t':t})
            info = r.finish(100.2)
            self.assertEqual(info['frames_written'], 6)
            self.assertEqual(info['presentation_origin_monotonic'],100.)
            self.assertTrue(rows[0]['missing_source'])
            for row in rows:
                if not row['missing_source']:
                    self.assertLessEqual(row['source_monotonic'],row['presentation_monotonic']+1e-8)
            outputs.append([r['presentation_monotonic'] for r in rows])
        self.assertEqual(outputs[0],outputs[1]);self.assertEqual(outputs[0],outputs[2])

    def test_missing_recorder_fails_before_start(self):
        with tempfile.TemporaryDirectory() as d, patch.object(rc.subprocess,'Popen',side_effect=OSError('injected')):
            recorder=rc.RecordingCamera(rc.DEFAULTS,d)
            with self.assertRaisesRegex(RuntimeError,'Required demo'): recorder.wait_ready()
            with self.assertRaises(RuntimeError): recorder.start()
            self.assertFalse(recorder.started)
            recorder.close()

    def test_health_pipe_detects_stall_drop_and_worker_exit(self):
        class Process:
            exit=None
            def poll(self):return self.exit
        camera=rc.RecordingCamera.__new__(rc.RecordingCamera)
        camera.required=True;camera.error=None;camera.health={};camera._health_buffer=b'';camera.process=Process()
        read,write=os.pipe();camera._status_read=read;os.set_blocking(read,False)
        try:
            now=time.monotonic()
            healthy=dict(ready=True,heartbeat_monotonic=now,last_capture_monotonic=now,recording_queue_drops=0)
            os.write(write,(json.dumps(healthy)+'\n').encode());camera.check()
            for update in [dict(last_capture_monotonic=now-2),dict(recording_queue_drops=1),dict(error='disk full')]:
                camera.error=None;os.write(write,(json.dumps({**healthy,**update})+'\n').encode())
                with self.assertRaises(RuntimeError):camera.check()
            camera.error=None;camera.health=healthy;camera.process.exit=1
            with self.assertRaises(RuntimeError):camera.check()
        finally:os.close(read);os.close(write)

    def test_finalize_cuts_async_stop_tail_without_overwriting_task_label(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)
            for name in ('front','side','overview'):
                writer=cv2.VideoWriter(str(output/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),30,(64,48))
                for _ in range(8):writer.write(np.zeros((48,64,3),np.uint8))
                writer.release()
            report=dict(outcome='fault',stop_outcome='success',shutdown={'homing':'failed'},
                        recording_camera={'status':'saved','source_video':{'all_received_frames_saved':True}})
            rows=''.join(json.dumps(dict(index=i,presentation_monotonic=100.+i/30))+'\n' for i in range(8))
            for name in ('video_timestamps.jsonl','overview_timestamps.jsonl','overview_capture_timestamps.jsonl'):
                (output/name).write_text(rows)
            (output/'overview_source.mkv').write_bytes(b'archive-presence-fixture')
            result=finalize_demo(output,report,dict(start_monotonic=100.,stop_monotonic=100.2),
                                 {n:n+'.avi' for n in ('front','side','overview')})
            self.assertTrue(result['media_valid']);self.assertTrue(result['task_success'])
            self.assertFalse(result['shutdown_ok']);self.assertEqual(result['expected_frames'],6)
            self.assertEqual(len(result['trimmed_after_stop']),3)
            self.assertTrue((output/'overview.uncut.avi').exists())
            (output/'video_timestamps.jsonl').unlink()
            result=finalize_demo(output,report,dict(start_monotonic=100.,stop_monotonic=100.2),
                                 {n:n+'.avi' for n in ('front','side','overview')})
            self.assertFalse(result['media_valid'])
            self.assertIn('Missing primary video frame map',result['errors'])

    def test_missing_video_is_invalid_and_timeout_is_unlabelled(self):
        with tempfile.TemporaryDirectory() as d:
            result=finalize_demo(d,{'outcome':'timeout'},dict(start_monotonic=100.,stop_monotonic=101.),
                                 dict(front='front.avi',side='side.avi',overview='overview.avi'))
            self.assertFalse(result['media_valid']);self.assertIsNone(result['task_success'])
            self.assertEqual(result['termination_reason'],'timeout')


if __name__=='__main__':unittest.main()
