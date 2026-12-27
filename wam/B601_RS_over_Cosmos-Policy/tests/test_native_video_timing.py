"""Original JPEG provenance and per-frame timing survive gaps and burst delivery."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np
from recording_camera import NativeMjpegTimeline, TimestampResampler, validate_capture_clock


class NativeVideoTimingTests(unittest.TestCase):
    def test_all_real_jpegs_and_pts_survive_bursts_and_long_gap(self):
        times = [0, .005, .009, .041234, .69, .9]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.mkv'
            native = NativeMjpegTimeline(path, 64, 48, 30)
            original = []
            display = []
            sampler = TimestampResampler(30, lambda image, row, mapping: display.append(mapping),
                                         clock_key='frame_monotonic')
            for i, t in enumerate(times):
                ok, jpeg = cv2.imencode('.jpg', np.full((48,64,3), i*40, np.uint8))
                self.assertTrue(ok)
                raw = jpeg.tobytes()
                original.append(raw)
                row = dict(frame_monotonic=1000000+t, frame_wall_estimate=2000000+t)
                mapping = native.push(raw, row)
                self.assertEqual(mapping['source_index'], i)
                self.assertEqual(mapping['source_jpeg_sha256'], hashlib.sha256(raw).hexdigest())
                sampler.push(i, row)
            summary = native.close()
            self.assertEqual(native.close(), summary)
            playback = sampler.finish()
            self.assertEqual(summary['frames_written'], len(times))
            self.assertGreater(playback['skipped_source_frames'], 0)
            self.assertGreater(playback['duplicated_frames'], 0)
            with av.open(str(path)) as container:
                packets = [(bytes(p), float(p.pts*p.time_base)) for p in container.demux(video=0) if p.size]
            self.assertEqual([p[0] for p in packets], original)
            for (_, pts), t in zip(packets, times):
                self.assertLessEqual(abs(pts-t), .001)
            with av.open(str(path)) as container:
                frames = list(container.decode(video=0))
            self.assertEqual(len(frames), len(times))
            for i, frame in enumerate(frames):
                expected = cv2.imdecode(np.frombuffer(original[i], np.uint8), cv2.IMREAD_COLOR)
                self.assertLess(np.abs(frame.to_ndarray(format='bgr24').astype(float)-expected).max(), 2)

    def test_clock_refuses_regression_future_stale_and_invalid_values(self):
        self.assertEqual(validate_capture_clock(100,100.02,99.9),100)
        for stamp, received, previous in [(0,1,None),(100,99,None),(100,106,None),
                                           (100,100.1,100),(float('nan'),101,None)]:
            with self.assertRaises(RuntimeError):
                validate_capture_clock(stamp,received,previous)

    def test_empty_archive_and_closed_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            native = NativeMjpegTimeline(Path(directory)/'empty.mkv',64,48,30)
            self.assertEqual(native.close()['frames_written'],0)
            with self.assertRaises(RuntimeError):native.push(b'jpeg',{})


if __name__ == '__main__':
    unittest.main()
