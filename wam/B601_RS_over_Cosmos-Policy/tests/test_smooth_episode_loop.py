"""Real serial state machine, fake motors/cameras/network. Never open hardware."""
import json,os,pty,signal,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def run(case):
    out=ROOT/'test-results'/f'{case}_{time.time_ns()}'
    master,slave=pty.openpty()
    p=subprocess.Popen([sys.executable,'-u',str(ROOT/'tests/test_episode_loop.py'),'child',case,str(out)],
                       stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    os.close(slave);lines=[]
    reader=threading.Thread(target=lambda:lines.extend(p.stdout),daemon=True);reader.start()
    began=time.monotonic();stopped=False;paused=False
    try:
        while p.poll() is None:
            log=out/'commands.jsonl'
            rows=[json.loads(x) for x in log.read_text().splitlines() if x.endswith('}')] if log.exists() else []
            policy=[r for r in rows if r['phase']=='policy']
            if policy and case=='smooth_interrupt' and not stopped:
                p.send_signal(signal.SIGINT);stopped=True
            if policy and case=='smooth_pause' and not paused:
                os.write(master,b'p');paused=True
            if paused and rows[-1]['phase']=='hold' and not stopped:
                os.write(master,b'p');stopped=True
            if time.monotonic()-began>40:raise AssertionError('Timeout '+''.join(lines))
            time.sleep(.03)
        reader.join(2)
        assert p.returncode==(1 if case in ('smooth_camera_fault','smooth_endpoint_fault') else 0),''.join(lines)
        report=json.loads((out/'report.json').read_text())
        rows=[json.loads(x) for x in (out/'commands.jsonl').read_text().splitlines()]
        policy=[r for r in rows if r['phase']=='policy']
        assert policy and report['auto_reset']['ok'],report
        assert (out/'SIMULATED_HARDWARE_ONLY').exists()
        if case=='smooth_endpoint_fault':
            assert report['outcome']=='fault' and len(report['errors'])==1,report
            assert 'endpoint mismatch; refusing altered final target' in report['errors'][0]
            assert not any(r['chunk_complete'] for r in policy)
            return dict(case=case,passed=True,hardware_used=False,altered_endpoint_sent=False,home_ok=True)
        if case=='smooth_camera_fault':
            assert report['outcome']=='fault' and len(report['errors'])==1,report
            assert 'camera gap during smoothed motion' in report['errors'][0]
            assert not any(r['chunk_complete'] for r in policy)
            assert report['camera_fault_diagnostics']['available'] is False
            return dict(case=case,passed=True,hardware_used=False,policy_sends=len(policy),home_ok=True)
        assert report['errors']==[],report
        if case=='smooth_interrupt':
            assert report['outcome']=='aborted' and not any(r['chunk_complete'] for r in policy)
        else:
            assert report['outcome']=='timeout',report
            full_queries=[]
            for qi in sorted({r['query_index'] for r in policy}):
                group=[r for r in policy if r['query_index']==qi]
                completed=[r for r in group if r['waypoint_complete']]
                if case=='smooth_pause' and not completed:continue
                consumed=[i for r in group for i in r['completed_waypoint_indices']]
                assert consumed==list(range(len(consumed)))
                source=json.loads((out/f'query_{qi:05d}.json').read_text())['actions']
                for r in group:
                    np.testing.assert_array_equal(r['raw_recorded_command'],source[r['source_action_index']])
                if not group[-1]['chunk_complete']:continue
                assert consumed==list(range(16))
                full_queries.append(qi)
                assert group[-1]['target_processing']=='continuous_chunk_quintic'
                np.testing.assert_allclose(group[-1]['executed_recorded_command'],source[-1],atol=1e-10)
                assert group[-1]['endpoint_contract_verified'] is True
                np.testing.assert_allclose(group[-1]['endpoint_error_deg'],0,atol=1e-7)
                np.testing.assert_allclose(group[-1]['target_velocity_deg_s'],0.,atol=1e-10)
                assert group[-1]['chunk_complete']
            assert full_queries
            assert report['policy_commands']>report['source_actions_completed']
            events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()]
            assert len([e for e in events if e['kind']=='chunk_started'])==len({r['query_index'] for r in policy})
            if case=='network_retry_smooth_success':
                assert report['communication_retry_attempts']==2 and report['discarded_responses']==0
        # Operator pause/reset are excluded from policy target derivative bounds.
        for prev,row in zip(rows,rows[1:]):
            if row['phase']=='policy':
                v=np.abs(np.array(row['sent_physical'])-prev['sent_physical'])/row['dt']
                assert np.all(v<=np.array([20.]*6+[60.])+1e-6),v
        return dict(case=case,passed=True,hardware_used=False,policy_sends=len(policy),
                    original_targets=report['source_actions_completed'])
    finally:
        if p.poll() is None:p.kill();p.wait()
        os.close(master)

if __name__=='__main__':
    print(json.dumps([run(c) for c in ('smooth_sequence','smooth_interrupt','smooth_pause','smooth_camera_fault','smooth_endpoint_fault')]))
