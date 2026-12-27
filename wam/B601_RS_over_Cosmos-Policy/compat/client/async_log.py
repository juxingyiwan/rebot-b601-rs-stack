"""Bounded, fail-closed JSONL output; disk I/O never runs on a control tick."""
import copy
import json
import queue
import threading
import time


class AsyncLog:
    def __init__(self, output, capacity=2048, opener=None):
        self.output=output
        self.queue=queue.Queue(maxsize=capacity)
        self.error=None
        self.closed=False
        self.written=0
        self._open=opener or (lambda path:path.open('w',encoding='utf-8',buffering=1))
        self.thread=threading.Thread(target=self._run,name='cosmos-log',daemon=True)
        self.thread.start()

    def check(self):
        if self.error is not None:raise OSError('Rollout logger failed: '+str(self.error))
        if self.closed:raise OSError('Rollout logger is closed')

    def append(self, target, row):
        self.check()
        if target not in ('events','commands'):raise ValueError('Unknown log stream')
        try:self.queue.put_nowait((target,copy.deepcopy(row)))
        except queue.Full as exc:
            self.error=OSError('Rollout log queue is full')
            raise self.error from exc

    def prediction(self, index, result, observation, actions):
        self.check()
        try:self.queue.put_nowait(('prediction',copy.deepcopy((index,result,observation,actions))))
        except queue.Full as exc:
            self.error=OSError('Rollout log queue is full')
            raise self.error from exc

    def _run(self):
        try:
            with self._open(self.output/'events.jsonl') as events, self._open(self.output/'commands.jsonl') as commands:
                while True:
                    item=self.queue.get()
                    if item is None:return
                    target,row=item
                    if target=='prediction':
                        import numpy as np
                        index,result,obs,actions=row
                        (self.output/f'query_{index:05d}.json').write_text(json.dumps(result,allow_nan=False))
                        np.savez(self.output/f'query_{index:05d}.npz',**obs,actions=actions)
                    else:(events if target=='events' else commands).write(json.dumps(row,allow_nan=False)+'\n')
                    self.written+=1
        except BaseException as exc:self.error=exc

    def close(self, timeout=5.):
        self.closed=True
        deadline=time.monotonic()+timeout
        if self.thread.is_alive():
            try:self.queue.put(None,timeout=max(0,deadline-time.monotonic()))
            except queue.Full:self.error=self.error or OSError('Log queue did not drain')
            self.thread.join(timeout=max(0,deadline-time.monotonic()))
        if self.thread.is_alive():self.error=self.error or OSError('Log writer did not terminate')
        return dict(written=self.written,error=str(self.error) if self.error else None,
                    worker_stopped=not self.thread.is_alive())
