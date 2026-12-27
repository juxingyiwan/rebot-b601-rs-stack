"""Fault injection only: no CAN, cameras, enable, or real motor targets."""
import io
import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np

from async_log import AsyncLog
from capture import CameraRecorder, CameraRecovering
from feedback import StaleFeedback, MotorFeedbackError, motor_fault_reason
from test_motor_temperature_fault import fake_monitor


def until(predicate, timeout=2):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if predicate():return
        time.sleep(.005)
    raise AssertionError('Test worker did not reach expected state')


class LogTests(unittest.TestCase):
    def test_slow_disk_is_not_control_backpressure_and_snapshot_is_owned(self):
        gate=threading.Event();entered=threading.Event();rows=[]
        class Sink:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def write(self,text):
                entered.set();gate.wait(2);rows.append(json.loads(text))
        with tempfile.TemporaryDirectory() as d:
            log=AsyncLog(Path(d),opener=lambda p:Sink())
            original={'values':[1]}
            log.append('commands',original);self.assertTrue(entered.wait(1))
            started=time.monotonic()
            for i in range(100):log.append('commands',{'i':i})
            self.assertLess(time.monotonic()-started,.1)
            original['values'][0]=9;gate.set()
            result=log.close()
            self.assertIsNone(result['error']);self.assertEqual(rows[0]['values'],[1])
            self.assertEqual(result['written'],101)

    def test_full_queue_fault_and_close_are_bounded(self):
        gate=threading.Event();entered=threading.Event()
        class Sink:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def write(self,text):entered.set();gate.wait(2)
        with tempfile.TemporaryDirectory() as d:
            log=AsyncLog(Path(d),capacity=1,opener=lambda p:Sink())
            log.append('commands',{});self.assertTrue(entered.wait(1));log.append('commands',{})
            with self.assertRaisesRegex(OSError,'full'):log.append('commands',{})
            started=time.monotonic();result=log.close(.05)
            self.assertLess(time.monotonic()-started,.15);self.assertIsNotNone(result['error'])
            gate.set();log.close()

    def test_disk_error_propagates_and_prediction_is_saved(self):
        with tempfile.TemporaryDirectory() as d:
            def fail(path):raise OSError('injected disk full')
            log=AsyncLog(Path(d),opener=fail)
            until(lambda:log.error is not None)
            with self.assertRaisesRegex(OSError,'disk full'):log.check()
            self.assertIsNotNone(log.close()['error'])
            log=AsyncLog(Path(d))
            obs={'primary_image':np.zeros((2,2,3),np.uint8)}
            log.prediction(3,{'index':3},obs,np.zeros((16,7)))
            obs['primary_image'][:]=255
            self.assertIsNone(log.close()['error'])
            self.assertEqual(np.load(Path(d)/'query_00003.npz')['primary_image'].max(),0)


class ShutdownRecoveryTests(unittest.TestCase):
    def stale(self):
        m=fake_monitor();m.latest={i:(time.time()-1.56,0) for i in range(1,8)}
        with self.assertRaises(StaleFeedback):m.snapshot()
        return m

    def reports(self,m):
        for index,motor in enumerate(m.robot.motors.values(),1):
            def report(value,index=index):m.latest[index]=(time.time(),0)
            motor.robstride_set_active_report.side_effect=report

    def test_stale_latches_until_explicit_shutdown_and_preserves_original_fault(self):
        m=self.stale();original=m.error
        self.reports(m)
        with self.assertRaises(StaleFeedback):m.snapshot()
        held=[]
        m.recover_for_shutdown(timeout_s=.4,settle_s=.08,hold=lambda s:held.append(s))
        self.assertGreaterEqual(len(held),2)
        self.assertTrue(m.shutdown_only);self.assertIsNone(motor_fault_reason(m.robot))
        self.assertEqual(m.error,original);self.assertEqual(m.robot._motor_fault_reason,original)
        for motor in m.robot.motors.values():
            motor.enable.assert_not_called();motor.clear_error.assert_not_called()

    def test_no_response_times_out_without_hold_or_authorization(self):
        m=self.stale();hold=Mock();started=time.monotonic()
        with self.assertRaises(StaleFeedback):
            m.recover_for_shutdown(timeout_s=.08,settle_s=.02,hold=hold)
        self.assertLess(time.monotonic()-started,.2)
        hold.assert_not_called();self.assertTrue(motor_fault_reason(m.robot))

    def test_thermal_fault_during_recovery_remains_permanent(self):
        m=self.stale();self.reports(m)
        next(iter(m.robot.motors.values())).get_state.return_value.t_mos=65.
        with self.assertRaises(MotorFeedbackError):m.recover_for_shutdown(timeout_s=.2,settle_s=.01)
        self.assertEqual(m.fault_kind,'permanent');self.assertTrue(motor_fault_reason(m.robot))
        for motor in m.robot.motors.values():motor.get_state.return_value.t_mos=30.
        with self.assertRaises(MotorFeedbackError):m.recover_for_shutdown(timeout_s=.2,settle_s=.01)

    def test_status_filters_and_transient_fault_are_latched(self):
        m=fake_monitor();original=dict(m.latest)
        def frame(**kw):
            return SimpleNamespace(**dict(dict(timestamp=time.time(),arbitration_id=0x020001FD,
                is_rx=True,is_extended_id=True,is_error_frame=False,is_remote_frame=False,dlc=8,data=bytes(8)),**kw))
        m._receive(frame(dlc=1,data=bytes(1)))
        m._receive(frame(data=bytes.fromhex('00c4560000000000')))
        m._receive(frame(arbitration_id=0x180001FD))
        self.assertEqual(m.latest,original)
        m._receive(frame(arbitration_id=0x020101FD))
        m._receive(frame())
        with self.assertRaisesRegex(MotorFeedbackError,'fault flags'):m.snapshot()

    def test_shutdown_probe_timeout_inhibits_home(self):
        from shutdown import prepare_shutdown_feedback
        m=fake_monitor();m.snapshot=lambda:time.sleep(2)
        result=prepare_shutdown_feedback(m.robot,m,lambda *a,**k:None)
        self.assertIn('HomingTimeout',result['error'])
        self.assertFalse(getattr(m.robot, '_native_home_inhibited', False))
        self.assertFalse(getattr(m, '_shutdown_home_authorized', False))


class FakeCamera:
    def __init__(self):self.bad=False;self.reopens=0;self.tick=0;self.skew=0
    def read_images(self):
        time.sleep(.01);self.tick+=1
        if self.bad:raise RuntimeError('injected unplug')
        return [np.full((2,2,3),self.tick%255,np.uint8)]*2,self.skew
    def reopen_cameras(self):self.reopens+=1


class CameraRecoveryTests(unittest.TestCase):
    def test_snapshot_300ms_boundary_includes_read_wait(self):
        for age,accepted in ((.151,True),(.299,True),(.301,False)):
            with self.subTest(age=age):
                c=CameraRecorder.__new__(CameraRecorder)
                c.lock=threading.Lock();c.error=None;c.gap_started=None;c.gap_reason=None
                c.generation=0;c.reopens=0;c.recovery_seconds=3.
                # Only 50ms since receipt, but read-start age controls admission.
                c.latest=([np.zeros((2,2,3),np.uint8)]*2,
                          dict(captured_monotonic=99.95,receive_duration=age-.05))
                with patch('capture.time.monotonic',return_value=100.):
                    if accepted:self.assertEqual(len(c.snapshot()[0]),2)
                    else:
                        with self.assertRaisesRegex(CameraRecovering,'images are stale'):c.snapshot()
                        self.assertIsNone(c.latest)
                        self.assertEqual(c.generation,1)

    def test_acquisition_accepts_200ms_but_rejects_over_300ms(self):
        for duration,accepted in ((.2,True),(.301,False)):
            with self.subTest(duration=duration),tempfile.TemporaryDirectory() as d:
                h=SimpleNamespace(camera_pair_timing=dict(
                    capture_started_monotonic=100.-duration,received_monotonic=100.))
                with patch('capture.threading.Thread.start'):
                    c=CameraRecorder(h,Path(d),record_immediately=False)
                def read():
                    c.stop.set()
                    return [np.zeros((2,2,3),np.uint8)]*2,0.
                h.read_images=read
                with patch('capture.time.monotonic',return_value=100.):c._run()
                self.assertEqual(c.latest is not None,accepted)
                if not accepted:self.assertEqual(c.gap_reason,'Late or unsynchronized camera pair')

    def test_reopen_new_generation_and_no_old_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            h=FakeCamera();c=CameraRecorder(h,Path(d),record_immediately=False)
            try:
                until(lambda:c.latest is not None);old=c.snapshot()[1]
                h.bad=True;until(lambda:c.gap_started is not None)
                with self.assertRaises(CameraRecovering):c.snapshot()
                h.bad=False;until(lambda:c.latest is not None)
                new=c.snapshot()[1]
                self.assertGreater(new['camera_generation'],old['camera_generation'])
                self.assertGreater(new['capture_index'],old['capture_index'])
                self.assertGreaterEqual(h.reopens,1)
            finally:c.close()

    def test_permanent_failure_has_bounded_reopens(self):
        with tempfile.TemporaryDirectory() as d:
            h=FakeCamera();h.bad=True;c=CameraRecorder(h,Path(d),record_immediately=False,max_reopens=2)
            until(lambda:c.error is not None)
            self.assertEqual(h.reopens,2)
            with self.assertRaisesRegex(RuntimeError,'reopen limit'):c.snapshot()
            with self.assertRaises(RuntimeError):c.close()

    def test_blocked_reader_watchdog_cannot_return_stale_frame(self):
        with tempfile.TemporaryDirectory() as d:
            h=FakeCamera();c=CameraRecorder(h,Path(d),record_immediately=False,recovery_seconds=.05)
            until(lambda:c.latest is not None)
            c.stop.set();c.thread.join()
            time.sleep(.31)
            with self.assertRaises(CameraRecovering):c.snapshot()
            time.sleep(.06)
            with self.assertRaisesRegex(RuntimeError,'timed out'):c.snapshot()
            with self.assertRaises(RuntimeError):c.close()

    def test_bad_pair_skew_never_publishes(self):
        with tempfile.TemporaryDirectory() as d:
            h=FakeCamera();h.skew=.1;c=CameraRecorder(h,Path(d),record_immediately=False,max_reopens=1)
            until(lambda:c.error is not None)
            self.assertIsNone(c.latest)
            with self.assertRaises(RuntimeError):c.close()

    def test_video_stall_does_not_block_capture_and_overflow_faults(self):
        gate=threading.Event();entered=threading.Event()
        class Writer:
            def __init__(self,*a):pass
            def isOpened(self):return True
            def write(self,image):entered.set();gate.wait(2)
            def release(self):pass
        with tempfile.TemporaryDirectory() as d,patch('capture.cv2.VideoWriter',Writer):
            h=FakeCamera();c=CameraRecorder(h,Path(d),video_capacity=2)
            try:
                self.assertTrue(entered.wait(1));until(lambda:c.error is not None)
                self.assertGreater(h.tick,3)
                self.assertIn('Video queue is full',c.error)
            finally:
                gate.set()
                with self.assertRaises(RuntimeError):c.close()





class CameraStreamTests(unittest.TestCase):
    def test_default_pair_admission_at_300ms_boundary(self):
        from camera_streams import CameraStreams
        for age,accepted in ((.299,True),(.301,False)):
            with self.subTest(age=age),patch('camera_streams.threading.Thread.start'):
                streams=CameraStreams(('fake-top','fake-side'),factory=lambda _:None)
                self.assertEqual(streams.max_age,.3)
                for frames in streams.frames:
                    frames.append((0,100.-age,99.95,np.zeros((2,2,3),np.uint8)))
                with patch('camera_streams.time.monotonic',return_value=100.):
                    if accepted:self.assertEqual(len(streams.pair(timeout=0)[0]),2)
                    else:
                        with self.assertRaisesRegex(RuntimeError,'No fresh synchronized camera pair'):
                            streams.pair(timeout=0)

    def test_independent_rates_skip_startup_frame_pair_fresh_and_release_on_owner(self):
        from camera_streams import CameraStreams
        owners={};released={}
        class Cap:
            def __init__(self,device):
                self.device=device;self.count=0;owners[device]=threading.get_ident()
            def set(self,*a):pass
            def isOpened(self):return True
            def read(self):
                self.count+=1
                time.sleep(.35 if self.count==1 else (.01 if self.device=='a' else .03))
                return True,np.full((480,640,3),self.count,np.uint8)
            def release(self):released[self.device]=threading.get_ident()
        streams=CameraStreams(('a','b'),factory=Cap)
        try:
            previous=None
            for _ in range(5):
                images,skew,timing=streams.pair(timeout=1)
                self.assertTrue(all(int(im[0,0,0])>=2 for im in images))
                self.assertLessEqual(skew,.05)
                self.assertLessEqual(time.monotonic()-timing['capture_started_monotonic'],.30)
                if previous:
                    self.assertTrue(all(a>b for a,b in zip(timing['camera_sequences'],previous)))
                previous=timing['camera_sequences']
        finally:streams.close()
        self.assertEqual(released,owners)
        self.assertNotIn(threading.get_ident(),owners.values())

    def test_blocked_device_never_released_by_other_thread(self):
        from camera_streams import CameraStreams
        gate=threading.Event();entered=threading.Event();released=[]
        class Cap:
            def __init__(self,device):self.device=device
            def set(self,*a):pass
            def isOpened(self):return True
            def read(self):
                entered.set();gate.wait(2)
                return True,np.zeros((480,640,3),np.uint8)
            def release(self):released.append(self.device)
        streams=CameraStreams(('a','b'),factory=Cap)
        try:
            self.assertTrue(entered.wait(1))
            with self.assertRaisesRegex(RuntimeError,'refusing concurrent'):streams.close(.02)
            self.assertEqual(released,[])
        finally:gate.set();streams.close()
        self.assertEqual(sorted(released),['a','b'])


if __name__=='__main__':unittest.main()
