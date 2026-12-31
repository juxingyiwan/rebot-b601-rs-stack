import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
"""PTY lifecycle tests with fake motors/cameras and delayed inference only."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import threading
import time


def child(case, output):
    import types
    import numpy as np
    import episode
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from wire import JOINTS
    main_thread=threading.get_ident()
    model=dict(position=np.zeros(7),enabled=set(),active_requests=0,max_requests=0,calls=0,reset_calls=0)
    class Motor:
        def __init__(self,name):self.name=name
        def robstride_get_param_i8(self,*args):return 0
        def enable(self):model['enabled'].add(self.name)
        def disable(self):model['enabled'].discard(self.name)
        def robstride_set_active_report(self,*args):pass
        def get_state(self):return types.SimpleNamespace(arbitration_id=0)
    class Hardware:
        def __init__(self):
            self.config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE')
            self.robot=types.SimpleNamespace(motors={n:Motor(n) for n in JOINTS},send_action=self.send,
                                             is_connected=True,disconnect=self.disconnect)
        def send(self,commands):
            assert threading.get_ident()==main_thread,'Worker accessed motor SDK'
            q=np.array([commands[n+'.pos']*self.config.joint_directions[n] for n in JOINTS])
            if model['enabled']:model['position']=q
            return {n+'.pos':float(v) for n,v in zip(JOINTS,q)}
        def close(self):pass
        def disconnect(self):
            import logging
            from shutdown import DRIVER_LOGGER
            assert threading.get_ident()==main_thread
            assert len(model['enabled'])==7,'Motors disabled before reset'
            model['reset_calls']+=1;model['position'][:6]=0
            logging.getLogger(DRIVER_LOGGER).info('safe_zero done.')
            for motor in self.robot.motors.values():motor.disable()
            self.robot.is_connected=False
    class Monitor:
        def __init__(self,*args):pass
        def snapshot(self):
            assert threading.get_ident()==main_thread,'Worker accessed feedback SDK'
            return model['position'].copy(),dict(feedback_age_max=.001,temperature_max=30)
        refresh_disabled=snapshot
        def close(self):pass
    class Camera:
        def __init__(self,*args):pass
        def snapshot(self):
            return [np.zeros((224,224,3),np.uint8)]*2,dict(captured_at=time.time(),captured_monotonic=time.monotonic(),camera_grab_skew_seconds=0)
        def close(self):pass
    def query(endpoint,observation,captured_at):
        model['calls']+=1;call=model['calls'];model['active_requests']+=1
        model['max_requests']=max(model['max_requests'],model['active_requests'])
        origin=np.asarray(observation['proprio']).copy()
        delay=.86 if case in ('serial_slow','async_slow') else (.1 if case=='async_fast' else .4)
        if case=='expired_prefetch' and call==3:delay=2.
        try:
            time.sleep(delay)
            if case=='label_pending_failure' and call==3:
                raise RuntimeError('INJECTED obsolete request failure')
            # A fixed local setpoint, not a real robot success benchmark.
            target=origin.copy();target[1]+=(8 if case=='unmatched_prefetch' else 4)
            raw=target/np.array([1,1,-1,-1,-1,1,6])
            actions=np.tile(raw,(16,1))
            return actions,dict(inference_seconds=delay,client_seconds=delay)
        finally:model['active_requests']-=1
    episode.ReadOnlyHardware=Hardware;episode.FeedbackMonitor=Monitor;episode.CameraRecorder=Camera;episode.query=query
    mode='serial' if case=='serial_slow' else 'async'
    duration='1' if case=='timeout' else ('6' if case in ('serial_slow','async_slow') else '10')
    sys.argv=['episode.py','--execute','--execution-mode',mode,'--duration',duration,'--output',output]
    if os.environ.get('B601_TEST_DISABLE_ACTION_FILTERS')=='1':
        sys.argv+=['--disable-action-filters','--prefetch-after-actions','0','--denoising-steps','5']
    if os.environ.get('B601_TEST_CONTINUOUS')=='1' and mode=='async':
        sys.argv+=['--prefetch-after-actions','0','--async-alignment','continuous','--alignment-corridor-deg','3',
                   '--denoising-steps','1','--compress-requests']
    try:episode.main()
    finally:
        assert not model['enabled'],'Fake motors not disabled'
        assert model['reset_calls']==1
        assert model['max_requests']==1,'More than one inference request in flight'
        (Path(output)/'SIMULATED_HARDWARE_ONLY').write_text('Fake motors, cameras and inference. No real hardware opened.\n')


def lines(path):
    result=[]
    if path.exists():
        for row in path.read_text().splitlines():
            try:result.append(json.loads(row))
            except json.JSONDecodeError:pass
    return result


def run(case):
    (PROJECT_ROOT/'test-results').mkdir(exist_ok=True)
    output=PROJECT_ROOT/'test-results'/('simulation_'+case+'_'+str(time.time_ns()))
    master,slave=pty.openpty()
    process=subprocess.Popen([sys.executable,'-u',__file__,'child',case,str(output)],stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    os.close(slave);transcript=[]
    reader=threading.Thread(target=lambda:transcript.extend(process.stdout),daemon=True);reader.start()
    started=time.monotonic();sent=set();pause_time=None
    try:
        while process.poll() is None:
            events=lines(output/'events.jsonl');now=time.monotonic()
            prefetch=any(e['kind']=='query_submitted' and e['prefetched'] for e in events)
            held=[e for e in events if e['kind']=='hold']
            if case in ('serial_slow','async_slow','timeout'):
                pass  # Deadline exits through driver reset without an extra key.
            elif case in ('pause_pending','label_pending_failure','stop_file'):
                if prefetch and 'trigger' not in sent:
                    if case=='pause_pending':os.write(master,b'p')
                    elif case=='label_pending_failure':os.write(master,b's')
                    else:(output/'STOP').touch()
                    sent.add('trigger');pause_time=now
                if case=='pause_pending' and pause_time and now-pause_time>.15 and 'resume' not in sent:
                    os.write(master,b'p');sent.add('resume')
                discarded=any(e['kind']=='response_discarded' for e in events)
                if case=='pause_pending' and discarded and pause_time and now-pause_time>1.8 and 'success' not in sent:
                    os.write(master,b's');sent.add('success')
            else:
                accepted=[e for e in events if e['kind']=='chunk_accepted']
                minimum=2 if case in ('expired_prefetch','unmatched_prefetch') else 4
                if len(accepted)>=minimum and 'success' not in sent:
                    os.write(master,b's');sent.add('success')
            if now-started>18:raise RuntimeError('Simulation timed out: '+case+' '+''.join(transcript))
            time.sleep(.015)
        reader.join(timeout=2)
        assert process.returncode==0,(case,''.join(transcript))
    finally:
        if process.poll() is None:process.kill();process.wait()
        os.close(master)
    report=json.loads((output/'report.json').read_text());events=lines(output/'events.jsonl');commands=lines(output/'commands.jsonl')
    assert not report['errors'],report
    assert report['auto_reset']['ok'],report
    assert len(report['motor_cleanup'])==7 and all(r['disabled'] for r in report['motor_cleanup']),report
    if case not in ('serial_slow','async_slow','timeout','stop_file'):assert report['outcome']=='success',report
    if case in ('serial_slow','async_slow','timeout'):assert report['outcome']=='timeout',report
    if case=='stop_file':assert report['outcome']=='aborted',report
    if case in ('pause_pending','label_pending_failure','stop_file'):assert report['discarded_responses']>0,report
    if case=='pause_pending':
        pause=next(e for e in events if e.get('reason')=='operator_pause')
        resumed=next(e for e in events if e['kind']=='resume')
        accepted=next(e for e in events if e['kind']=='chunk_accepted' and e['monotonic']>resumed['monotonic'])
        assert not any(c['phase']=='policy' and pause['monotonic']<=c['monotonic']<accepted['monotonic']-.01 for c in commands)
    overlap=0
    for submitted in (e for e in events if e['kind']=='query_submitted' and e['prefetched']):
        ready=next((e for e in events if e['kind']=='response_ready' and e['index']==submitted['index']),None)
        if ready:
            overlap+=sum(c['phase']=='policy' and submitted['monotonic']<=c['monotonic']<ready['monotonic'] for c in commands)
    if case in ('async_slow','async_fast'):assert overlap>0,(case,events)
    if case=='async_fast':assert any(e['kind']=='response_ready' and e['remaining_actions']>0 for e in events)
    first_send_gaps=[]
    if os.environ.get('B601_TEST_CONTINUOUS')=='1' and case!='serial_slow':
        for submitted in (e for e in events if e['kind']=='query_submitted' and e['prefetched']):
            started=next(e for e in events if e['kind']=='chunk_started' and abs(e['first_action_sent_monotonic']-submitted['after_action_sent_monotonic'])<.001)
            gap=submitted['monotonic']-started['first_action_sent_monotonic']
            assert 0<=gap<.02,gap
            assert submitted['remaining_actions']>=0
            first_send_gaps.append(gap)
        assert first_send_gaps,events
    if os.environ.get('B601_TEST_DISABLE_ACTION_FILTERS')=='1':
        accepted=[e for e in events if e['kind']=='chunk_accepted']
        assert report['rejected_queries']==0 and report['skipped_prefix_actions']==0,report
        assert all(e['action_count']==16 and e['alignment']=='filters_disabled_full_chunk' for e in accepted),events
        if case=='expired_prefetch':assert any(e['age']>1.8 for e in accepted),events
        config=json.loads((output/'config.json').read_text())
        assert config['action_filters_disabled'] and config['denoising_steps']==5,config
        assert not any(config[k] for k in ('response_age_check_enabled','response_trajectory_check_enabled','action_prefix_trimming_enabled')),config
    elif case in ('expired_prefetch','unmatched_prefetch'):
        rejected=next(e for e in events if e['kind']=='chunk_rejected')
        fresh=next(e for e in events if e['kind']=='query_submitted' and e['monotonic']>rejected['monotonic'])
        assert not fresh['prefetched'],events
        accepted=next(e for e in events if e['kind']=='chunk_accepted' and e['monotonic']>rejected['monotonic'])
        assert not any(c['phase']=='policy' and rejected['monotonic']<=c['monotonic']<accepted['monotonic']-.01 for c in commands)
    # Before the final stop, execution remains ordered within every response.
    groups={}
    for c in commands:
        if c['phase']=='policy':groups.setdefault(c['query_index'],[]).append(c['source_action_index'])
    for seq in groups.values():
        assert seq==list(range(seq[0],seq[0]+len(seq))),seq
        if os.environ.get('B601_TEST_DISABLE_ACTION_FILTERS')=='1':assert seq[0]==0,seq
    active=sum(c['dt'] for c in commands if c['phase']=='policy')
    waiting=sum(c['dt'] for c in commands if c['phase']=='waiting_for_inference')
    return dict(case=case,passed=True,hardware_used=False,output=str(output),
                max_first_send_to_prefetch_seconds=max(first_send_gaps) if first_send_gaps else None,
                policy_seconds=active,waiting_seconds=waiting,policy_fraction=active/(active+waiting),
                overlap_policy_frames=overlap,maximum_control_dt=max(c['dt'] for c in commands),
                rejected_queries=report['rejected_queries'],skipped_prefix_actions=report['skipped_prefix_actions'])


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='child':child(sys.argv[2],sys.argv[3])
    else:
        (PROJECT_ROOT/'test-results').mkdir(exist_ok=True)
        results=[]
        cases=sys.argv[1:] or ('async_fast','pause_pending','label_pending_failure','stop_file','timeout','serial_slow','async_slow','expired_prefetch','unmatched_prefetch')
        for case in cases:
            result=run(case);results.append(result);print(json.dumps(result),flush=True)
        (PROJECT_ROOT/'test-results'/('async_loop_report_extra.json' if sys.argv[1:] else 'async_loop_report.json')).write_text(json.dumps(results,indent=2)+'\n')
