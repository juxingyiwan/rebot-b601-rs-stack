"""The production leader runtime, under real paired lifecycle and fake motors."""
from dataclasses import replace
import os
import signal
import time

import pytest

from evo_rlt.adapters.lerobot.rebot.dual_session import PairStopped
from tests.rebot.test_session import pair, check_traces  # noqa: F401
from tests.rebot.test_leader import simulated_runtime


@pytest.mark.parametrize('finish', ['release', 'reset', 'cancel', 'sigint'])
def test_unified_physical_transition_and_all_exits_preserve_homing(pair, finish):
    pair.owners = tuple(replace(spec, runtime_factory=simulated_runtime) for spec in pair.owners)
    pair.prepare(); pair.connect()
    time.sleep(.08)
    start = time.monotonic()
    pair.set_manual(True)
    assert time.monotonic()-start >= 2.
    assert pair.snapshots()['leader']['manual_ready']
    pair.send(pair.action())
    if finish == 'release':
        pair.set_manual(False)
        assert pair.control.mode == 'position'
        pair.park()
    elif finish == 'reset':
        pair.park(); pair.connect()
        assert pair.control.mode == 'position'
        pair.park()
    else:
        if finish == 'sigint': os.kill(os.getpid(), signal.SIGINT)
        else: pair.session.request_stop()
        with pytest.raises(PairStopped): pair.park()
    check_traces(pair, 3 if finish == 'reset' else 2)
