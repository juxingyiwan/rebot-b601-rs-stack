"""Inject a blocked send into fake hardware and retain the faulting stage."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class ControlTimingTests(unittest.TestCase):
    def test_stall_preserves_deadline_guard_and_records_previous_send(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'episode'
            master,slave=pty.openpty()
            try:
                result=subprocess.run([sys.executable,'-u',str(ROOT/'tests/test_episode_loop.py'),
                    'child','control_stall',str(output)],stdin=slave,stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,timeout=30)
            finally:
                os.close(slave);os.close(master)
            self.assertEqual(result.returncode,0,result.stdout)
            self.assertTrue((output/'SIMULATED_HARDWARE_ONLY').is_file(),result.stdout)
            report=json.loads((output/'report.json').read_text())
            self.assertNotEqual(report['outcome'],'fault')
            events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
            delayed=next(event for event in events if event['kind']=='control_tick_delayed')
            self.assertEqual(delayed['stage'],'deadline_check')
            self.assertGreater(delayed['control_dt_s'],.15)


if __name__=='__main__':unittest.main()
