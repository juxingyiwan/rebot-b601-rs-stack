"""Each VideoCapture has one owner thread; pair fresh frames by timestamps."""
from collections import deque
import itertools
import threading
import time
import cv2

CAMERA_MAX_AGE_SECONDS = 0.300


class CameraStreams:
    def __init__(self, devices, *, factory=None, max_age=CAMERA_MAX_AGE_SECONDS, max_skew=.05):
        self.devices=tuple(devices);self.max_age=max_age;self.max_skew=max_skew
        if len(self.devices)!=2:raise ValueError('Expected two cameras')
        self.factory=factory or (lambda device:cv2.VideoCapture(device,cv2.CAP_V4L2))
        self.stop=threading.Event();self.condition=threading.Condition()
        self.frames=[deque(maxlen=4),deque(maxlen=4)];self.delivered=[-1,-1]
        self.errors=[None,None];self.closed=False
        self.phases=['opening','opening']
        self.read_started=[None,None];self.last_read=[None,None]
        self.late_reads=[0,0]
        self.threads=[threading.Thread(target=self._read,args=(i,),daemon=True,
            name='cosmos-camera-'+str(i)) for i in range(2)]
        for thread in self.threads:thread.start()

    def _read(self,index):
        cap=None;sequence=0
        try:
            cap=self.factory(self.devices[index])
            self._set_phase(index,'configuring MJPG')
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            self._set_phase(index,'configuring size/fps/buffer')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,30);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            if not cap.isOpened():raise RuntimeError('Cannot open '+str(self.devices[index]))
            while not self.stop.is_set():
                with self.condition:
                    self.phases[index]='reading frame'
                    started=time.monotonic();self.read_started[index]=started
                ok,frame=cap.read();received=time.monotonic()
                with self.condition:
                    self.read_started[index]=None
                    self.last_read[index]=(started,received)
                    self.phases[index]='validating/converting frame'
                    if received-started>self.max_age:self.late_reads[index]+=1
                if not ok or frame is None or frame.shape!=(480,640,3):
                    raise RuntimeError('Invalid camera frame: '+str(self.devices[index]))
                # Initial V4L2 stream startup can take > 0.8 seconds. Discard it;
                # subsequent acquisitions must still satisfy the normal age limit.
                if received-started>self.max_age:continue
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                with self.condition:
                    self.frames[index].append((sequence,started,received,rgb))
                    sequence+=1;self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.errors[index]=f'{self.devices[index]} ({self.phases[index]}): {exc}'
                self.condition.notify_all()
        finally:
            self._set_phase(index,'releasing')
            try:
                if cap is not None:cap.release()
            finally:self._set_phase(index,'stopped')

    def _set_phase(self,index,phase):
        with self.condition:self.phases[index]=phase

    def diagnostics(self,now=None):
        """Bounded metadata snapshot; never wait on a reader during fault homing."""
        now=time.monotonic() if now is None else now
        if not self.condition.acquire(blocking=False):
            return dict(available=False,reason='camera metadata lock busy',monotonic=now)
        try:
            cameras=[]
            for i,device in enumerate(self.devices):
                latest=self.frames[i][-1] if self.frames[i] else None
                read=self.last_read[i];started=self.read_started[i]
                cameras.append(dict(device=str(device),phase=self.phases[i],error=self.errors[i],
                    sequence=None if latest is None else latest[0],
                    delivered_sequence=self.delivered[i],
                    last_valid_read_start_age_s=None if latest is None else now-latest[1],
                    last_valid_received_age_s=None if latest is None else now-latest[2],
                    read_in_progress_s=None if started is None else now-started,
                    last_read_duration_s=None if read is None else read[1]-read[0],
                    last_read_completed_age_s=None if read is None else now-read[1],
                    late_reads_discarded=self.late_reads[i]))
            return dict(available=True,monotonic=now,max_age_s=self.max_age,
                        max_skew_s=self.max_skew,cameras=cameras)
        finally:self.condition.release()

    def _diagnostics(self,now):
        # Called with the condition held; identify a stalled camera even when
        # its backend has not returned from open/set/read with an exception.
        result=[]
        for i,device in enumerate(self.devices):
            latest=self.frames[i][-1] if self.frames[i] else None
            state=('no valid frame' if latest is None else
                   f'last received {now-latest[2]:.3f}s ago, sequence {latest[0]}')
            result.append(f'{device}: {self.phases[i]}, {state}')
        return '; '.join(result)

    def pair(self, timeout=2.):
        deadline=time.monotonic()+timeout
        with self.condition:
            while True:
                if self.closed:raise RuntimeError('Camera streams closed')
                if any(self.errors):raise RuntimeError('; '.join(e for e in self.errors if e))
                now=time.monotonic();pairs=[]
                for a,b in itertools.product(*self.frames):
                    if a[0]<=self.delivered[0] or b[0]<=self.delivered[1]:continue
                    if now-min(a[1],b[1])>self.max_age:continue
                    if abs(a[2]-b[2])>self.max_skew:continue
                    pairs.append((a,b))
                if pairs:
                    a,b=max(pairs,key=lambda pair:(min(pair[0][2],pair[1][2]),
                                                  -abs(pair[0][2]-pair[1][2])))
                    self.delivered=[a[0],b[0]]
                    timing=dict(capture_started_monotonic=min(a[1],b[1]),
                        received_monotonic=max(a[2],b[2]),
                        camera_received_monotonic=[a[2],b[2]],
                        camera_sequences=[a[0],b[0]])
                    return [a[3],b[3]],abs(a[2]-b[2]),timing
                remaining=deadline-now
                if remaining<=0:
                    raise RuntimeError('No fresh synchronized camera pair; '+self._diagnostics(now))
                self.condition.wait(min(.05,remaining))

    def close(self, timeout=1.):
        self.closed=True;self.stop.set()
        with self.condition:self.condition.notify_all()
        deadline=time.monotonic()+timeout
        for thread in self.threads:thread.join(max(0,deadline-time.monotonic()))
        if any(thread.is_alive() for thread in self.threads):
            with self.condition:
                details=self._diagnostics(time.monotonic())
            raise RuntimeError('Camera reader is blocked; refusing concurrent release/reopen; '+details)

