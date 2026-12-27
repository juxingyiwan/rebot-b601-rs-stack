"""Exercise overview lifecycle in the CLI with fake cameras and motors only."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def child(case,output):
    import numpy as np
    import episode
    import recording_camera
    import demo_protocol
    demo_protocol.finalize_demo=lambda *a,**kw: {"status":"validated"}
    from tests.test_episode_loop import fake_child
    events=[]
    class Overview:
        def __init__(self,*a,**kw):
            self.started=False;self.checks=0;events.append('created')
        def wait_ready(self):events.append('ready')
        def check(self):
            if self.started:self.checks+=1
            if case=='ordinary' and self.checks>=25:raise RuntimeError('INJECTED overview recording failure')
        def start(self,**kw):self.started=True;events.append('started')
        def stop_recording(self,stopped=None):events.append('stopped')
        def close(self):
            events.append('closed')
            return dict(status='failed' if case=='ordinary' else 'saved',error='injected' if case=='ordinary' else None,control_dependency=False)
    recording_camera.RecordingCamera=Overview
    original=episode.main
    def wrapped():
        sys.argv+=['--duration=1','--recording-camera-json',json.dumps(dict(enabled=True,device='/fixture/overview'))]
        if case.startswith('ood'):
            sys.argv+=['--robot-init-radius-rad=.1','--robot-init-hold-seconds=.1','--robot-init-settle-timeout-s=.5']
        if case=='ood_failed':
            base=episode.FeedbackMonitor
            class Monitor(base):
                def snapshot(self):return np.zeros(7),dict(feedback_age_max=.001,temperature_max=30)
                refresh_disabled=snapshot
            episode.FeedbackMonitor=Monitor
        try:original()
        finally:(Path(output)/'overview_fixture.json').write_text(json.dumps(events))
    episode.main=wrapped
    fake_child('preflight_only' if case=='preflight' else ('horizon8_robot_init' if case.startswith('ood') else 'horizon8_normal'),output)


class EpisodeTests(unittest.TestCase):
    def run_case(self,case):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'episode';master,slave=pty.openpty()
            try:
                p=subprocess.run([sys.executable,__file__,'child',case,str(output)],stdin=slave,
                                 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=25)
            finally:os.close(slave);os.close(master)
            self.assertTrue((output/'SIMULATED_HARDWARE_ONLY').exists(),p.stdout)
            report=json.loads((output/'report.json').read_text())
            events=json.loads((output/'overview_fixture.json').read_text())
            if case=='ood_failed':
                self.assertEqual(p.returncode,1,p.stdout)
                self.assertEqual(report['policy_commands'],0)
                self.assertEqual(events,['created','ready','stopped','closed'])
            elif case=='preflight':
                self.assertEqual(p.returncode,0,p.stdout)
                self.assertFalse(events)
            else:
                self.assertEqual(p.returncode,1 if case=='ordinary' else 0,p.stdout)
                self.assertGreater(report['policy_commands'],0)
                self.assertEqual(events,['created','ready','started','stopped','closed'])
                self.assertEqual(report['outcome'],'fault' if case=='ordinary' else 'timeout')
                self.assertTrue(report['auto_reset']['ok'])
                window=report['recording']
                self.assertLessEqual(window['stop_monotonic']-window['start_monotonic'],1.00001)
                self.assertGreaterEqual(window['start_monotonic'],report['startup_home']['completed_monotonic'])
                rows=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
                kinds=[r['kind'] for r in rows]
                self.assertLess(kinds.index('recording_stopped'),kinds.index('shutdown_started'))
                shutdown=next(row for row in rows if row['kind']=='shutdown_started')
                self.assertLess(shutdown['monotonic']-window['deadline_monotonic'],.2)
                if case=='ood':
                    self.assertLess(kinds.index('robot_init_completed'),kinds.index('recording_started'))
                    if 'robot_init_ready' in kinds:self.assertLess(kinds.index('robot_init_ready'),kinds.index('recording_started'))
                commands=[json.loads(line) for line in (output/'commands.jsonl').read_text().splitlines()]
                self.assertTrue(all(row['control_timing']['planning_done_monotonic']<window['stop_monotonic'] for row in commands))
    def test_required_camera_failure_stops_and_homes(self):self.run_case('ordinary')
    def test_ood_record_gate_starts_after_initialization(self):self.run_case('ood')
    def test_ood_failure_never_starts_overview_recording(self):self.run_case('ood_failed')
    def test_headless_preflight_never_opens_overview(self):self.run_case('preflight')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':child(sys.argv[2],sys.argv[3])
    else:unittest.main()
