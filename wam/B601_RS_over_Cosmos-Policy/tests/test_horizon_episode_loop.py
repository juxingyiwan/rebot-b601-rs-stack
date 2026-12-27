"""Full serial loop with mock hardware: prefix and fresh observation.

Network failures and cancellation are covered by test_p0_episode_loop and
test_transport_failstop; failed requests no longer retry or resume actions.
"""
import json,os,pty,signal,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def run(case):
    out=ROOT/'test-results'/f'{case}_{time.time_ns()}'
    master,slave=pty.openpty()
    p=subprocess.Popen([sys.executable,'-u',str(ROOT/'tests/test_episode_loop.py'),'child',case,str(out)],
                       stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    os.close(slave);lines=[];reader=threading.Thread(target=lambda:lines.extend(p.stdout),daemon=True);reader.start()
    start=time.monotonic();stopped=False
    try:
        while p.poll() is None:
            if case.endswith('_cancel') and 'SIM_NETWORK_RETRY' in ''.join(lines) and not stopped:
                p.send_signal(signal.SIGINT);stopped=True
            if time.monotonic()-start>25:raise AssertionError('Timeout '+''.join(lines))
            time.sleep(.02)
        reader.join(2);assert p.returncode==0,''.join(lines)
        report=json.loads((out/'report.json').read_text())
        config=json.loads((out/'config.json').read_text())
        rows=[json.loads(x) for x in (out/'commands.jsonl').read_text().splitlines()]
        events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()]
        policy=[r for r in rows if r['phase']=='policy']
        assert config['chunk_size']==16 and config['execution_horizon']==8
        assert report['errors']==[] and report['auto_reset']['ok'],report
        assert (out/'SIMULATED_HARDWARE_ONLY').exists()
        if case.endswith('_cancel'):
            assert report['outcome']=='aborted' and not policy
            return dict(case=case,passed=True,hardware_used=False)
        assert report['outcome']=='timeout',report
        discarded=[e for e in events if e['kind']=='response_discarded']
        assert report['discarded_responses']==len(discarded)
        stop=next(e for e in events if e['kind']=='stop_requested')
        assert all(e['reason']=='shutdown' and e['monotonic']>=stop['monotonic'] for e in discarded)
        queries=sorted({r['query_index'] for r in policy});assert len(queries)>=2
        prior_end=None;prior_target=None;consumed_total=0;full_queries=0
        for qi in queries:
            group=[r for r in policy if r['query_index']==qi]
            done=[r for r in group if r['waypoint_complete']]
            consumed=[i for r in group for i in r['completed_waypoint_indices']]
            assert consumed==list(range(len(consumed)))
            consumed_total+=len(consumed)
            assert all(0<=r['source_action_index']<8 for r in group)
            q=json.loads((out/f'query_{qi:05d}.json').read_text());a=np.asarray(q['actions'])
            assert a.shape==(16,7)
            # The unselected 80-degree tail must not affect the trajectory.
            shoulder=np.array([r['driver_target_physical'][1] for r in group])
            assert np.all(shoulder>=q['state'][1]-1e-9)
            assert np.all(shoulder<=a[7,1]+1e-9)
            for row in group:
                np.testing.assert_array_equal(row['raw_recorded_command'],a[row['source_action_index']])
            accepted=next(e for e in events if e['kind']=='chunk_accepted' and e['index']==qi)
            assert accepted['predicted_action_count']==16 and accepted['action_count']==8
            assert accepted['smoothing_fit']['endpoint_preserved'] is True
            if prior_end is not None:
                assert q['captured_monotonic']-q.get('receive_duration',0)>=prior_end
                np.testing.assert_allclose(q['state'],prior_target,atol=1e-10)
            if not group[-1]['chunk_complete']:
                assert qi==queries[-1]
                continue
            assert consumed==list(range(8))
            full_queries+=1
            np.testing.assert_allclose(group[-1]['executed_recorded_command'],a[7],atol=1e-10)
            assert group[-1]['endpoint_contract_verified'] is True
            np.testing.assert_allclose(group[-1]['target_velocity_deg_s'],0.,atol=1e-10)
            finished=next(e for e in events if e['kind']=='chunk_completed' and e['index']==qi)
            assert finished['executed_original_actions']==8 and finished['planned_tail_actions']==8
            prior_end=finished['last_action_sent_monotonic'];prior_target=done[-1]['sent_physical']
        assert full_queries>=2
        assert report['source_actions_completed']==consumed_total
        assert report['planned_tail_actions']==8*len(queries)
        assert len(policy)>report['source_actions_completed']
        if case.startswith('network_retry_'):
            q=json.loads((out/'query_00003.json').read_text())
            assert q['communication_attempts']==3 and report['communication_retry_attempts']==2
        return dict(case=case,passed=True,hardware_used=False,chunks=len(queries),
                    predicted_per_chunk=16,executed_original_per_chunk=8,
                    fresh_observations_verified=True,control_sends=len(policy))
    finally:
        if p.poll() is None:p.kill();p.wait()
        os.close(master)

if __name__=='__main__':
    print(json.dumps([run('horizon8_sequence')]))
