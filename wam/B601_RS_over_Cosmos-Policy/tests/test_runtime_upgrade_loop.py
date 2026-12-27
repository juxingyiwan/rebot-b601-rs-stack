"""End-to-end CLI tests with fake motor/camera classes, using a Linux PTY."""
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
    original=episode.main
    def wrapped():
        sys.argv+=['--duration=1.5','--execution-horizon=8','--smooth-actions=false']
        queries=[0];gap=[None];robots=[];policy_sent=[False]
        hardware=episode.ReadOnlyHardware
        class Hardware(hardware):
            def __init__(self):
                super().__init__();robots.append(self.robot)
            def send(self,command):
                result=super().send(command)
                if queries[0]>=2 and any(abs(v)>.01 for v in command.values()):policy_sent[0]=True
                return result
        episode.ReadOnlyHardware=Hardware
        query=episode.query
        def counted(*a,**k):
            queries[0]+=1
            return query(*a,**k)
        episode.query=counted
        base=episode.CameraRecorder
        class Camera(base):
            def snapshot(self):
                if case=='camera_startup_home' and robots and getattr(robots[0],'_b601_home_phase',None)=='startup':
                    raise RuntimeError('INJECTED camera lost during startup homing')
                if case=='camera_active_policy' and policy_sent[0]:
                    raise RuntimeError('INJECTED camera lost after policy command')
                if case in ('camera_recover','camera_timeout') and queries[0]>=2:
                    if gap[0] is None:gap[0]=time.monotonic()
                    if case=='camera_timeout':raise RuntimeError('INJECTED camera recovery timed out')
                    elapsed=time.monotonic()-gap[0]
                    if elapsed<.4:raise episode.CameraRecovering('INJECTED camera gap')
                images,meta=super().snapshot()
                meta['camera_generation']=int(gap[0] is not None or (case=='camera_generation' and queries[0]>=2))
                return images,meta
        episode.CameraRecorder=Camera
        if case=='disk_fault':
            base_log=episode.AsyncLog
            class Log(base_log):
                def append(self,target,row):
                    if target=='commands' and queries[0]>=2:
                        self.error=OSError('INJECTED disk failure')
                    return super().append(target,row)
            episode.AsyncLog=Log
        original()
    episode.main=wrapped
    fake_child('nonzero_start' if case=='camera_startup_home' else 'runtime_upgrade',output)


class UpgradeLoopTests(unittest.TestCase):
    def run_case(self,case):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        out=Path(temporary.name)/'episode';master,slave=pty.openpty()
        try:
            p=subprocess.run([sys.executable,'-u',__file__,'child',case,str(out)],
                stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
        finally:os.close(slave);os.close(master)
        self.assertTrue((out/'SIMULATED_HARDWARE_ONLY').is_file(),p.stdout)
        report=json.loads((out/'report.json').read_text())
        events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
        rows=[json.loads(s) for s in (out/'commands.jsonl').read_text().splitlines()]
        self.assertTrue(report['auto_reset']['ok'],p.stdout)
        self.assertTrue(report['auto_reset']['zero_verified'],p.stdout)
        self.assertTrue(all(m['disabled'] for m in report['motor_cleanup']),p.stdout)
        return p,report,events,rows

    def test_camera_gap_immediately_homes_and_does_not_resume(self):
        p,r,events,rows=self.run_case('camera_recover')
        self.assertEqual(p.returncode,1,p.stdout);self.assertEqual(r['outcome'],'fault')
        fault=next(e for e in events if e['kind']=='camera_fault_return_home')
        shutdown=next(e for e in events if e['kind']=='shutdown_started')
        self.assertLess(shutdown['monotonic']-fault['monotonic'],.15)
        self.assertTrue(any(e['kind']=='response_discarded' for e in events))
        self.assertFalse(any(e['kind']=='camera_recovered' for e in events))
        self.assertEqual(r['policy_commands'],0)

    def test_camera_timeout_homes_before_disabling(self):
        p,r,events,rows=self.run_case('camera_timeout')
        self.assertEqual(p.returncode,1,p.stdout);self.assertEqual(r['policy_commands'],0)
        self.assertIn('camera recovery timed out',str(r['errors']))

    def test_quickly_recovered_camera_generation_still_homes(self):
        p,r,events,rows=self.run_case('camera_generation')
        self.assertEqual(p.returncode,1,p.stdout);self.assertEqual(r['policy_commands'],0)
        self.assertIn('acquisition was interrupted',str(r['errors']))

    def test_camera_during_homing_cannot_inhibit_return(self):
        p,r,events,rows=self.run_case('camera_startup_home')
        self.assertEqual(p.returncode,1,p.stdout);self.assertEqual(r['policy_commands'],0)
        self.assertTrue(r['startup_home']['ok'])
        self.assertTrue(any(abs(v)>0 for v in r['before_startup_home_physical']))
        self.assertTrue(any(e['kind']=='home_telemetry_failed' for e in events))
        self.assertIn('camera lost during startup homing',str(r['errors']))

    def test_camera_after_policy_stops_further_commands_and_homes(self):
        p,r,events,rows=self.run_case('camera_active_policy')
        self.assertEqual(p.returncode,1,p.stdout);self.assertEqual(r['policy_commands'],1)
        fault=next(e for e in events if e['kind']=='camera_fault_return_home')
        self.assertFalse(any(row['phase']=='policy' and row['monotonic']>=fault['monotonic'] for row in rows))

    def test_disk_failure_cannot_mask_cleanup(self):
        p,r,events,rows=self.run_case('disk_fault')
        self.assertEqual(p.returncode,1,p.stdout)
        self.assertEqual(r['outcome'],'fault');self.assertIn('disk failure',str(r['errors']))

    def test_native_schedule_keeps_fresh_observation_without_fixed_settle(self):
        p,r,events,rows=self.run_case('native')
        self.assertEqual(p.returncode,0,p.stdout)
        completed=[e for e in events if e['kind']=='chunk_completed']
        self.assertTrue(completed)
        waits=[]
        for end in completed:
            following=[e for e in events if e['kind']=='query_submitted' and e['monotonic']>end['monotonic']]
            if following:waits.append(following[0]['monotonic']-end['monotonic'])
        self.assertTrue(waits);self.assertLess(max(waits),.12)
        self.assertTrue(all(e['executed_original_actions']==8 for e in completed))
        policy=[row for row in rows if row['phase']=='policy']
        self.assertTrue(policy);self.assertLess(max(row['dt'] for row in policy),.15)
        self.assertEqual(r['rejected_queries'],0)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':child(sys.argv[2],sys.argv[3])
    else:unittest.main()

