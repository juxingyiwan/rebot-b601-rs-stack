from datetime import datetime
import json
import logging
import os
import time
from .access import PROJECT_ROOT, runtime_runs_root


class Journal:
    @classmethod
    def create(cls):
        return cls(runtime_runs_root()/'b601_lifecycle'/f'{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}_{time.time_ns()}')

    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=False)
        self.file = (directory/'events.jsonl').open('x', encoding='utf-8', buffering=1)

    def __call__(self, kind, **fields):
        self.file.write(json.dumps(dict(time=time.time(), event=kind, **fields), ensure_ascii=False, default=str)+'\n')
        if kind in ('home_requested','home_verified','home_failed','fault_holding','emergency_release','disable_started','disconnected'):
            logging.getLogger(__name__).warning('B601 %s: %s', kind, fields)

    def close(self):
        self.file.close()
