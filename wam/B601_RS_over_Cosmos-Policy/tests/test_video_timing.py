"""Verify playback time and real-frame provenance under capture jitter and gaps."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from recording_camera import TimestampResampler


class VideoTimingTests(unittest.TestCase):
    def render(self, times, fps=30):
        output=[]
        sampler=TimestampResampler(fps, lambda image,row,mapping:output.append((image,row,mapping)))
        for i,t in enumerate(times):sampler.push(i, {'received_monotonic':1000000+t})
        summary=sampler.finish()
        self.assertEqual(sampler.finish(),summary)
        self.assertEqual(len(output),summary['frames_written'])
        for image,row,mapping in output:
            self.assertEqual(image,mapping['source_index'])
            self.assertLessEqual(row['received_monotonic'],mapping['presentation_monotonic']+1e-8)
        return output,summary

    def test_fifteen_fps_capture_has_real_duration_at_thirty_fps(self):
        output,s=self.render([i/15 for i in range(31)])
        self.assertEqual(len(output),61)
        self.assertEqual(s['duplicated_frames'],30)
        self.assertAlmostEqual(s['source_fps'],15)
        self.assertAlmostEqual(s['duration_s'],2+1/30)

    def test_gap_holds_previous_image_without_inventing_motion(self):
        output,s=self.render([0,.05,.2,.21,.9],10)
        self.assertEqual([x[0] for x in output],[0,1,2,3,3,3,3,3,3,4])
        self.assertAlmostEqual(s['duration_s'],1)
        self.assertAlmostEqual(s['max_source_gap_s'],.69)

    def test_high_rate_capture_is_sampled_without_slow_motion(self):
        output,s=self.render([i/60 for i in range(61)])
        self.assertEqual([x[0] for x in output],list(range(0,61,2)))
        self.assertEqual(s['skipped_source_frames'],30)
        self.assertEqual(s['duplicated_frames'],0)

    def test_fractional_end_is_within_one_output_frame(self):
        for times in ([0],[0,.032,.091,.413],[0,.034,.1,.9,1.01]):
            _,s=self.render(times)
            self.assertGreaterEqual(s['duration_s']+1e-8,times[-1]+1/30)
            self.assertLess(s['duration_s']-(times[-1]+1/30),1/30+1e-8)

    def test_invalid_clocks_fail_instead_of_unbounded_padding(self):
        for bad in [float('nan'),float('inf'),-1,0,11]:
            sampler=TimestampResampler(30,lambda *a:None)
            sampler.push(0,{'received_monotonic':0})
            with self.assertRaises(ValueError):sampler.push(1,{'received_monotonic':bad})
        sampler=TimestampResampler(30,lambda *a:None)
        self.assertEqual(sampler.finish()['frames_written'],0)
        with self.assertRaises(RuntimeError):sampler.push(1,{'received_monotonic':1})

    def test_real_avi_decodes_to_exact_causal_source_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.avi';writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),30,(64,48))
            self.assertTrue(writer.isOpened());mapping=[]
            def emit(frame,row,m):writer.write(frame);mapping.append(m)
            sampler=TimestampResampler(30,emit)
            for i in range(16):sampler.push(np.full((48,64,3),i*12,np.uint8),{'received_monotonic':i/15})
            s=sampler.finish();writer.release();capture=cv2.VideoCapture(str(p));decoded=[]
            while True:
                ok,frame=capture.read()
                if not ok:break
                decoded.append(float(frame.mean()))
            capture.release();self.assertEqual(len(decoded),31)
            for mean,m in zip(decoded,mapping):self.assertLess(abs(mean-m['source_index']*12),2)
            self.assertAlmostEqual(s['duration_s'],31/30)


if __name__=='__main__':unittest.main()
