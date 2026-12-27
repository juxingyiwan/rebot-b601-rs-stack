"""Exercise actual episode teardown with fake motors/cameras and failed requests."""
import json,os,pty,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def run(case):
    out=ROOT/'test-results'/f'p0_{case}_{time.time_ns()}'
    master,slave=pty.openpty()
    process=subprocess.Popen([sys.executable,'-u',str(ROOT/'tests/test_episode_loop.py'),'child',case,str(out)],
                             stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    os.close(slave)
    try:
        text,_=process.communicate(timeout=25)
        assert process.returncode==1,text
        report=json.loads((out/'report.json').read_text())
        assert report['outcome']=='fault' and report['policy_commands']==0,report
        assert report['auto_reset']['ok'] and report['auto_reset']['disconnected'],report
        assert len(report['motor_cleanup'])==7 and all(x['disabled'] for x in report['motor_cleanup']),report
        assert (out/'SIMULATED_HARDWARE_ONLY').is_file()
        config=json.loads((out/'config.json').read_text())
        assert config['response_age_check_enabled'] and config['response_trajectory_check_enabled'],config
        if case.startswith('response_'):assert report['rejected_queries']==3,report
        else:
            assert report.get('communication_retry_attempts',0)==0,report
            assert ('lost HTTP reply' if case=='network_drop' else 'pending action discarded') in str(report['errors']),report
        return dict(case=case,passed=True,hardware_used=False,policy_commands=0,auto_reset=True,output=str(out))
    finally:
        if process.poll() is None:process.kill();process.wait()
        os.close(master)

if __name__=='__main__':print(json.dumps([run(c) for c in ('network_drop','network_deadline','response_expired','response_drift')]))
