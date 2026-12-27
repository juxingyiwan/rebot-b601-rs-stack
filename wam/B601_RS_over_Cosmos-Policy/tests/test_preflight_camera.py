"""Disabled preflight camera faults, using fake hardware only."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def child(case,output):
    import episode
    from tests.test_episode_loop import fake_child
    main=episode.main
    def wrapped():
        queries=[0];gap=[None]
        def counted(*a,**kw):
            import numpy as np
            queries[0]+=1
            actions=np.zeros((16,7))
            return actions,dict(inference_seconds=.01,client_seconds=.01,actions=actions.tolist())
        episode.query=counted
        base=episode.CameraRecorder
        class Camera(base):
            def snapshot(self):
                if queries[0]==1:
                    if gap[0] is None:gap[0]=time.monotonic()
                    if case=='fatal':raise RuntimeError('INJECTED wrist unavailable permanently')
                    if case=='timeout' or time.monotonic()-gap[0]<.12:
                        raise episode.CameraRecovering('INJECTED wrist USB disconnect')
                images,meta=super().snapshot()
                meta['camera_generation']=int(gap[0] is not None)
                return images,meta
        episode.CameraRecorder=Camera
        main()
    episode.main=wrapped
    fake_child('preflight_only',output)

class PreflightCameraTests(unittest.TestCase):
    def run_case(self,case):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'episode';master,slave=pty.openpty()
            try:
                p=subprocess.run([sys.executable,__file__,'child',case,str(out)],stdin=slave,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=15)
            finally:os.close(slave);os.close(master)
            self.assertTrue((out/'SIMULATED_HARDWARE_ONLY').exists(),p.stdout)
            report=json.loads((out/'report.json').read_text())
            events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
            self.assertEqual(report['policy_commands'],0)
            self.assertEqual(report['motor_cleanup'],[])
            self.assertEqual(report['auto_reset']['reason'],'motors_not_fully_enabled')
            return p,report,events

    def test_recovered_generation_requires_new_preflight_query_without_enabling(self):
        p,r,events=self.run_case('recover')
        self.assertEqual(p.returncode,0,p.stdout)
        self.assertTrue(r['preflight_passed']);self.assertEqual(r['outcome'],'preflight_only')
        self.assertTrue(any(e['kind']=='preflight_camera_wait' for e in events))
        self.assertTrue(any(e['kind']=='preflight_camera_ready' for e in events))
        rejected=[e for e in events if e['kind']=='preflight_response_rejected']
        self.assertEqual(len(rejected),1)
        self.assertIn('Camera restarted',rejected[0]['reason'])

    def test_permanent_fault_stays_disabled(self):
        p,r,_=self.run_case('fatal')
        self.assertEqual(p.returncode,1,p.stdout)
        self.assertFalse(r['preflight_passed'])
        self.assertIn('wrist unavailable permanently',str(r['errors']))

    def test_recovering_wait_is_bounded(self):
        started=time.monotonic();p,r,_=self.run_case('timeout')
        self.assertLess(time.monotonic()-started,8)
        self.assertEqual(p.returncode,1,p.stdout)
        self.assertIn('Preflight camera recovery timed out',str(r['errors']))

    def test_original_device_failure_survives_closed_stream_error(self):
        from capture import CameraRecorder
        c=CameraRecorder.__new__(CameraRecorder)
        c.gap_started=None;c.generation=0;c.reopens=0;c.recovery_seconds=3.;c.error=None
        c._gap('Invalid wrist camera frame');c._gap('Camera streams closed')
        self.assertEqual(c.gap_reason,'Invalid wrist camera frame')
        c.gap_started=time.monotonic()-4;c._gap('Camera streams closed')
        self.assertIn('Invalid wrist camera frame',c.error)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':child(sys.argv[2],sys.argv[3])
    else:unittest.main()
