"""Fresh paired acquisition, bounded recovery, independent lossless video writer."""
import json
import queue
import threading
import time
import cv2
from camera_streams import CAMERA_MAX_AGE_SECONDS
from recording_camera import TimestampResampler, _save


class CameraRecovering(RuntimeError):
    """Acquisition gap; enabled robot episodes stop and return home."""


class CameraRecorder:
    def __init__(self, hardware, output, *, record_immediately=True, recovery_seconds=3.,
                 max_reopens=6, video_capacity=60):
        self.hardware=hardware;self.output=output
        self.lock=threading.Lock();self.stop=threading.Event()
        self.latest=None;self.error=None;self.gap_started=None;self.gap_reason=None
        self.generation=0;self.reopens=0
        self.last_gap_diagnostics=None
        self.recovery_seconds=recovery_seconds;self.max_reopens=max_reopens
        self.record_after=time.monotonic() if record_immediately else None
        self.record_before=None
        self.video_queue=queue.Queue(maxsize=video_capacity)
        self.video_thread=threading.Thread(target=self._write_video,daemon=True,name='cosmos-video')
        self.thread=threading.Thread(target=self._run,daemon=True,name='cosmos-camera')
        self.video_thread.start();self.thread.start()

    def start_recording(self, started=None, deadline=None):
        if self.error:raise RuntimeError('Camera recorder: '+self.error)
        with self.lock:
            if self.record_after is None:
                self.record_after=time.monotonic() if started is None else started
                self.record_before=deadline
            return self.record_after

    def stop_recording(self, stopped=None):
        with self.lock:
            stopped=time.monotonic() if stopped is None else stopped
            self.record_before=stopped if self.record_before is None else min(self.record_before,stopped)

    def _gap(self, reason):
        # Caller holds lock. Retrying never resets the recovery deadline.
        if self.gap_started is None:
            self.gap_started=time.monotonic();self.generation+=1;self.reopens=0
            self.gap_reason=reason
            latest=getattr(self,'latest',None)
            self.last_gap_diagnostics=dict(reason=reason,monotonic=self.gap_started,
                last_pair=None if latest is None else dict(latest[1]),
                streams=self._stream_diagnostics(self.gap_started))
        self.latest=None
        if time.monotonic()-self.gap_started>=self.recovery_seconds:
            self.error='Camera recovery timed out: '+self.gap_reason

    def _stream_diagnostics(self,now):
        streams=getattr(getattr(self,'hardware',None),'camera_streams',None)
        if streams is None:return dict(available=False,reason='no stream metadata')
        try:return streams.diagnostics(now=now)
        except Exception as exc:return dict(available=False,reason=str(exc))

    def fault_diagnostics(self):
        # Freeze the first gap before recovery can replace its camera state.
        if not self.lock.acquire(blocking=False):
            return dict(available=False,reason='recorder metadata lock busy')
        try:
            gap=getattr(self,'last_gap_diagnostics',None)
            now=time.monotonic()
            return dict(monotonic=now,error=self.error,
                last_pair=None if self.latest is None else dict(self.latest[1]),
                streams=self._stream_diagnostics(now),
                last_acquisition_gap=None if gap is None else dict(gap))
        finally:self.lock.release()

    def _run(self):
        capture_index=0;video_index=0
        try:
            while not self.stop.is_set():
                started=time.monotonic()
                try:
                    images,skew=self.hardware.read_images();received=time.monotonic()
                    timing=getattr(self.hardware,'camera_pair_timing',None)
                    if timing:
                        started=timing['capture_started_monotonic'];received=timing['received_monotonic']
                    if len(images)!=2 or received-started>CAMERA_MAX_AGE_SECONDS or not 0<=skew<=.05:
                        raise RuntimeError('Late or unsynchronized camera pair')
                except Exception as exc:
                    with self.lock:
                        self._gap(str(exc))
                        if self.error:raise RuntimeError(self.error)
                        if self.reopens>=self.max_reopens:raise RuntimeError('Camera reopen limit reached: '+str(exc))
                        self.reopens+=1
                    if self.stop.wait(.1):break
                    try:self.hardware.reopen_cameras()
                    except Exception as reopen_error:
                        # Preserve the original device failure across reopen attempts.
                        # A closed old stream must not mask the acquisition fault.
                        pass
                    continue
                with self.lock:
                    if self.error:raise RuntimeError(self.error)
                    if self.gap_started is not None and received-self.gap_started>=self.recovery_seconds:
                        raise RuntimeError('Camera recovery timed out before fresh frame')
                    if self.gap_started is not None and started<self.gap_started:
                        continue  # Drop an acquisition already in flight at gap onset.
                    self.gap_started=None;self.gap_reason=None;self.reopens=0
                    record_after=self.record_after;record_before=self.record_before;generation=self.generation
                recorded=(record_after is not None and started>=record_after
                          and (record_before is None or received<record_before))
                entry=dict(index=video_index if recorded else -1,capture_index=capture_index,
                    recorded=recorded,captured_monotonic=received,
                    captured_at=time.time()-(time.monotonic()-received),
                    camera_grab_skew_seconds=skew,receive_duration=received-started,
                    camera_generation=generation)
                if timing:entry.update(timing)
                if recorded:
                    try:self.video_queue.put_nowait((images,dict(entry)))
                    except queue.Full:raise RuntimeError('Video queue is full; recording cannot keep up')
                    video_index+=1
                with self.lock:self.latest=(images,entry)
                capture_index+=1
        except Exception as exc:self.error=str(exc)

    def _write_video(self):
        writers=[];timestamps=capture_timestamps=resampler=None
        try:
            while True:
                item=self.video_queue.get()
                try:
                    if item is None:return
                    images,entry=item
                    before=getattr(self,'record_before',None)
                    if before is not None and entry['captured_monotonic']>=before:continue
                    if timestamps is None:
                        for name in ('top','wrist'):
                            writer=cv2.VideoWriter(str(self.output/(name+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),30,(640,480))
                            writers.append(writer)
                            if not writer.isOpened():raise RuntimeError('Could not open video recorder')
                        timestamps=(self.output/'camera_timestamps.jsonl').open('w',buffering=1)
                        capture_timestamps=(self.output/'camera_capture_timestamps.jsonl').open('w',buffering=1)
                        def emit(frames,source,mapping):
                            for writer,image in zip(writers,frames):writer.write(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
                            timestamps.write(json.dumps({**source,**mapping})+'\n')
                        resampler=TimestampResampler(30,emit,clock_key='captured_monotonic',start_time=getattr(self,'record_after',None))
                    capture_timestamps.write(json.dumps(entry)+'\n')
                    resampler.push(images,entry)
                finally:self.video_queue.task_done()
        except Exception as exc:self.error='Video writer: '+str(exc)
        finally:
            if resampler is not None:
                try:
                    before=getattr(self,'record_before',None)
                    if before is not None:before=min(before,time.monotonic())
                    summary=resampler.finish(end_time=before)
                    summary['recording_window']=dict(start_monotonic=getattr(self,'record_after',None),
                                                     stop_monotonic=before)
                    _save(self.output/'camera_video_timing.json',summary)
                except Exception as exc:self.error=self.error or 'Video timing finalization: '+str(exc)
            if timestamps is not None:timestamps.close()
            if capture_timestamps is not None:capture_timestamps.close()
            for writer in writers:writer.release()

    def snapshot(self):
        with self.lock:
            if self.error:raise RuntimeError('Camera recorder: '+self.error)
            if self.latest is not None:
                images,meta=self.latest
                if time.monotonic()-(meta['captured_monotonic']-meta['receive_duration'])>CAMERA_MAX_AGE_SECONDS:
                    self._gap('Camera images are stale')
                else:return [im.copy() for im in images],dict(meta)
            if self.gap_started is None:raise CameraRecovering('Waiting for first camera pair')
            self._gap(self.gap_reason)
            if self.error:raise RuntimeError(self.error)
            raise CameraRecovering(self.gap_reason)

    def close(self):
        self.stop.set();self.thread.join(timeout=3)
        if self.thread.is_alive():
            # Never release a VideoCapture concurrently with a blocked read.
            self.hardware._camera_reader_stuck=True
        if self.video_thread.is_alive():
            try:self.video_queue.put(None,timeout=1)
            except queue.Full:self.error=self.error or 'Video queue did not drain'
            self.video_thread.join(timeout=3)
        if self.thread.is_alive() or self.video_thread.is_alive():
            raise RuntimeError('Camera/video worker did not terminate')
        if self.error:raise RuntimeError(self.error)

