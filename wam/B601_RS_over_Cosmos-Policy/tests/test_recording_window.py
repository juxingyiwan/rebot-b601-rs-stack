"""Real encoders with synthetic frames only; no cameras or motors are opened."""
import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
import av
import cv2
import numpy as np
try:
    from experiments.b601.runtime import recording_camera as rc
except ModuleNotFoundError:
    import recording_camera as rc


class RecordingWindowTests(unittest.TestCase):
    def test_primary_encoders_exclude_queued_frames_at_or_after_deadline(self):
        with tempfile.TemporaryDirectory() as d:
            try:
                from experiments.b601.runtime.telemetry import Telemetry
            except ModuleNotFoundError:
                from capture import CameraRecorder
                owner=CameraRecorder.__new__(CameraRecorder)
                owner.output=Path(d);owner.video_queue=queue.Queue();owner.error=None
                owner.record_after=100.;owner.record_before=100.3
                for i,t in enumerate((100.,100.1,100.3,101.)):
                    image=np.full((480,640,3),i*60,np.uint8)
                    owner.video_queue.put(([image,image],dict(index=i,capture_index=i,captured_monotonic=t,recorded=True)))
                owner.video_queue.put(None);owner._write_video()
                path=Path(d)/'camera_timestamps.jsonl';source='source_index'
            else:
                owner=Telemetry.__new__(Telemetry)
                owner.cfg=N(save_rollout=True,control=N(hz=30));owner.path=Path(d)
                owner.queue=queue.Queue();owner.closing=threading.Event();owner.closing.set()
                owner.error=None;owner.written=0;owner.display_stream=None
                owner.stream=N(log=lambda *a,**k:None);owner.rr=N(EncodedImage=lambda **k:None)
                owner._streams=lambda:[];owner.start_recording(100.,100.3)
                for i,t in enumerate((100.,100.1,100.3,101.)):
                    image=np.full((48,64,3),i*60,np.uint8)
                    row=dict(index=i,monotonic=t,image_monotonic=t,wall_time=t,captured_wall=t,
                        phase='hold',observed_physical=None,driver_target_physical=None,executed_recorded_command=None)
                    owner.queue.put((dict(front=image,side=image),row))
                owner._run();path=Path(d)/'video_timestamps.jsonl';source='source_sample_index'
            self.assertIsNone(owner.error)
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows),9)
            self.assertTrue(all(row[source]<2 for row in rows))
            self.assertTrue(all(row['presentation_monotonic']<100.3 for row in rows))

    def test_tail_holds_only_until_explicit_stop(self):
        frames=[]
        sampler=rc.TimestampResampler(30,lambda image,row,mapping:frames.append(mapping))
        sampler.push(0,dict(received_monotonic=100.))
        sampler.push(1,dict(received_monotonic=100.2))
        result=sampler.finish(end_time=100.5)
        self.assertEqual(result['frames_written'],15)
        self.assertAlmostEqual(result['final_frame_duration_s'],.3)
        self.assertTrue(all(m['presentation_monotonic']<100.5 for m in frames))
        self.assertEqual(sampler.finish(end_time=200),result)

    def test_native_tail_ends_at_cutoff_without_new_image(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.mkv'
            native=rc.NativeMjpegTimeline(path,64,48,30)
            _,jpeg=cv2.imencode('.jpg',np.zeros((48,64,3),np.uint8))
            for stamp in (100.,100.2):
                native.push(jpeg.tobytes(),dict(frame_monotonic=stamp,frame_wall_estimate=stamp))
            result=native.close(end_time=100.5)
            self.assertAlmostEqual(result['final_frame_duration_s'],.3)
            with av.open(str(path)) as container:
                packets=[p for p in container.demux(video=0) if p.size]
                self.assertEqual(len(packets),2)
                self.assertAlmostEqual(float((packets[-1].pts+packets[-1].duration)*packets[-1].time_base),.5,places=3)

    def run_window(self,early):
        class Capture:
            count=0
            stamp=0.
            def __init__(self,*a):pass
            def isOpened(self):return True
            def set(self,*a):return True
            def get(self,key):
                return {cv2.CAP_PROP_FOURCC:cv2.VideoWriter_fourcc(*'MJPG'),
                    cv2.CAP_PROP_FRAME_WIDTH:64,cv2.CAP_PROP_FRAME_HEIGHT:48,
                    cv2.CAP_PROP_FPS:30,cv2.CAP_PROP_BUFFERSIZE:2,
                    cv2.CAP_PROP_POS_MSEC:self.stamp*1000}[key]
            def read(self):
                time.sleep(.01);Capture.count+=1;self.stamp=time.monotonic()
                ok,jpeg=cv2.imencode('.jpg',np.full((48,64,3),Capture.count%255,np.uint8))
                return ok,jpeg.reshape(1,-1)
            def release(self):pass
        with tempfile.TemporaryDirectory() as d,patch.object(cv2,'VideoCapture',Capture),patch.object(rc.os,'nice'):
            commands=queue.Queue();results=[]
            worker=threading.Thread(target=lambda:results.append(rc.run_worker(rc.DEFAULTS,d,iter(commands.get,None))))
            worker.start()
            try:
                time.sleep(.06)
                begin=time.monotonic();end=begin+.25
                commands.put(f'start {begin} {begin+5 if early else end}\n')
                time.sleep(.14 if early else .32)
                if early:
                    end=time.monotonic();commands.put(f'end {end}\n')
                count=Capture.count
                time.sleep(.18)  # Simulated shutdown homing; acquisition stays alive.
                self.assertGreater(Capture.count,count+5)
                commands.put('stop\n');worker.join(3)
                self.assertFalse(worker.is_alive())
                result=results[0];self.assertEqual(result['status'],'saved',result)
                rows=[json.loads(line) for line in (Path(d)/'overview_capture_timestamps.jsonl').read_text().splitlines()]
                self.assertGreater(len(rows),4)
                self.assertTrue(all(begin<=r['frame_monotonic']<end for r in rows))
                self.assertAlmostEqual(result['timing']['end_monotonic'],end)
                self.assertTrue(result['source_video']['all_received_frames_saved'])
                span=end-rows[0]['frame_monotonic']
                self.assertLess(abs(result['timing']['duration_s']-span),2/30+1e-6)
            finally:
                commands.put('stop\n');commands.put(None);worker.join(3)

    def test_deadline_excludes_shutdown_frames_even_before_close(self):self.run_window(False)
    def test_early_exit_closes_window_before_homing(self):self.run_window(True)


if __name__=='__main__':unittest.main()
