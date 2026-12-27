"""Fault injection only; no cameras, CAN, or motor commands."""
import sys
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch
import numpy as np


class CameraStartupDiagnosticsTests(unittest.TestCase):
    def test_stalled_camera_named_and_release_stays_in_owner_thread(self):
        from camera_streams import CameraStreams
        release=threading.Event()
        owners={};released={}
        class Cap:
            def __init__(self,device):
                self.device=device;owners[device]=threading.get_ident()
            def set(self,*args):return True
            def isOpened(self):return True
            def read(self):
                if self.device=='top-test':release.wait(3)
                time.sleep(.005)
                return True,np.zeros((480,640,3),dtype=np.uint8)
            def release(self):released[self.device]=threading.get_ident()
        streams=CameraStreams(('top-test','side-test'),factory=Cap)
        try:
            with self.assertRaisesRegex(RuntimeError,'top-test: reading frame, no valid frame'):
                streams.pair(timeout=.15)
            diagnostic=streams.diagnostics()
            top,side=diagnostic['cameras']
            self.assertTrue(diagnostic['available'])
            self.assertIsNone(top['sequence'])
            self.assertGreater(top['read_in_progress_s'],.1)
            self.assertIsNotNone(side['sequence'])
            self.assertLess(side['last_valid_received_age_s'],.1)
            with self.assertRaisesRegex(RuntimeError,'Camera reader is blocked.*top-test'):
                streams.close(timeout=.01)
            self.assertNotIn('top-test',released)
        finally:
            release.set();streams.close(timeout=1)
        self.assertEqual(owners,released)

    def test_diagnostics_do_not_wait_for_busy_metadata_lock(self):
        from camera_streams import CameraStreams
        entered=threading.Event();release=threading.Event()
        with patch('camera_streams.threading.Thread.start'):
            streams=CameraStreams(('top','side'))
        def hold():
            with streams.condition:entered.set();release.wait(2)
        worker=threading.Thread(target=hold);worker.start()
        try:
            self.assertTrue(entered.wait(1));started=time.monotonic()
            diagnostic=streams.diagnostics()
            self.assertLess(time.monotonic()-started,.1)
            self.assertFalse(diagnostic['available'])
        finally:release.set();worker.join(1)

    def test_late_read_is_visible_even_when_frame_is_discarded(self):
        from camera_streams import CameraStreams
        with patch('camera_streams.threading.Thread.start'):
            streams=CameraStreams(('top','side'))
        class Cap:
            def set(self,*args):pass
            def isOpened(self):return True
            def read(self):
                streams.stop.set()
                return True,np.zeros((480,640,3),dtype=np.uint8)
            def release(self):pass
        streams.factory=lambda _:Cap()
        with patch('camera_streams.time.monotonic',side_effect=[100.,100.35]):
            streams._read(1)
        side=streams.diagnostics(now=101.)['cameras'][1]
        self.assertIsNone(side['sequence'])
        self.assertEqual(side['late_reads_discarded'],1)
        self.assertAlmostEqual(side['last_read_duration_s'],.35)
        self.assertIsNone(side['read_in_progress_s'])

    def test_first_gap_preserves_metadata_after_camera_recovers(self):
        from capture import CameraRecorder,CameraRecovering
        from pathlib import Path
        hardware=types.SimpleNamespace(camera_streams=Mock())
        hardware.camera_streams.diagnostics.return_value={'available':True,'cameras':[{'sequence':7}]}
        with patch('capture.threading.Thread.start'):
            recorder=CameraRecorder(hardware,Path('.'),record_immediately=False)
        recorder.latest=([np.zeros((2,2,3),np.uint8)]*2,
                         dict(captured_monotonic=99.95,receive_duration=.251))
        with patch('capture.time.monotonic',return_value=100.):
            with self.assertRaisesRegex(CameraRecovering,'images are stale'):recorder.snapshot()
        hardware.camera_streams.diagnostics.return_value={'available':True,'cameras':[{'sequence':8}]}
        diagnostic=recorder.fault_diagnostics()
        self.assertIsNone(recorder.latest)
        self.assertEqual(diagnostic['streams']['cameras'][0]['sequence'],8)
        gap=diagnostic['last_acquisition_gap']
        self.assertEqual(gap['streams']['cameras'][0]['sequence'],7)
        self.assertEqual(gap['last_pair']['captured_monotonic'],99.95)
        import json
        json.dumps(diagnostic)  # No pixel arrays or native camera handles escape.

    def test_diagnostic_failure_does_not_replace_camera_fault(self):
        from capture import CameraRecorder,CameraRecovering
        from pathlib import Path
        hardware=types.SimpleNamespace(camera_streams=Mock())
        hardware.camera_streams.diagnostics.side_effect=RuntimeError('diagnostic unavailable')
        with patch('capture.threading.Thread.start'):
            recorder=CameraRecorder(hardware,Path('.'),record_immediately=False)
        recorder.latest=([np.zeros((2,2,3),np.uint8)]*2,
                         dict(captured_monotonic=99.95,receive_duration=.251))
        with patch('capture.time.monotonic',return_value=100.):
            with self.assertRaisesRegex(CameraRecovering,'images are stale'):recorder.snapshot()
        self.assertEqual(recorder.generation,1)
        self.assertFalse(recorder.fault_diagnostics()['streams']['available'])

    def construct_failure(self,original,cleanup=None):
        import client
        bus=Mock()
        class Follower:
            def __init__(self,config):self.motors={}
            def _add_motors_to_bus(self):pass
        bridge=types.ModuleType('motorbridge');bridge.Controller=Mock(return_value=bus)
        robot=types.ModuleType('lerobot_robot_seeed_b601')
        robot.SeeedB601RSFollower=Follower
        robot.SeeedB601RSFollowerConfig=lambda **kw:kw
        with patch.dict(sys.modules,{'motorbridge':bridge,'lerobot_robot_seeed_b601':robot}), \
             patch.object(client.ReadOnlyHardware,'reopen_cameras',side_effect=original):
            if cleanup is None:
                try:client.ReadOnlyHardware()
                except BaseException as result:return result,bus
            else:
                with patch.object(client.ReadOnlyHardware,'close',side_effect=cleanup):
                    try:client.ReadOnlyHardware()
                    except BaseException as result:return result,bus
        self.fail('Expected initialization to fail')

    def test_original_failure_survives_cleanup_failure_in_report_text(self):
        original=RuntimeError('top-test: no valid frame')
        exc,_=self.construct_failure(original,RuntimeError('Camera reader is blocked'))
        self.assertIn(str(original),str(exc))
        self.assertIn('Camera reader is blocked',str(exc))
        self.assertIs(exc.__cause__,original)

    def test_successful_cleanup_keeps_original_exception(self):
        original=ValueError('camera unavailable')
        exc,bus=self.construct_failure(original)
        self.assertIs(exc,original)
        bus.close_bus.assert_called_once();bus.close.assert_called_once()

    def test_interrupt_is_not_converted_to_runtime_error(self):
        original=KeyboardInterrupt()
        exc,_=self.construct_failure(original,RuntimeError('blocked cleanup'))
        self.assertIs(exc,original)
        self.assertIn('blocked cleanup',exc.__notes__[0])


if __name__=='__main__':unittest.main()
