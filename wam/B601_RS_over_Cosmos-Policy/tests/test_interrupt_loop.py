"""Signal-driven CLI tests: all motors, cameras, HTTP and reset are simulated."""
import json
import os
from pathlib import Path
import pty
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]


def run(case):
    out=ROOT/'test-results'/f'simulation_{case}_{time.time_ns()}'
    master,slave=pty.openpty()
    process=subprocess.Popen([sys.executable,'-u',str(ROOT/'tests/test_episode_loop.py'),
                              'child',case,str(out)],stdin=slave,stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,text=True)
    os.close(slave);transcript=[]
    reader=threading.Thread(target=lambda:transcript.extend(process.stdout),daemon=True);reader.start()
    started=time.monotonic();sent=False;repeated=False
    try:
        while process.poll() is None:
            text=''.join(transcript)
            trigger=('SIM_PREFLIGHT_QUERY' if case=='preflight_interrupt' else
                     'SIM_STARTUP_HOME' if case=='startup_interrupt' else
                     'SIM_PENDING_QUERY' if case=='ctrl_c_pending' else '开始普通')
            if trigger in text and not sent and case not in ('enable_failure','preflight_only'):
                # After the startup banner, wait until the main loop has fully enabled fake motors.
                time.sleep(.1)
                signum={'sigterm':signal.SIGTERM,'sighup':signal.SIGHUP}.get(case,signal.SIGINT)
                process.send_signal(signum);sent=True
            if case=='repeated_interrupt' and 'SIM_RESET_STARTED' in text and not repeated:
                process.send_signal(signal.SIGINT);repeated=True
            if time.monotonic()-started>12:raise AssertionError('Timed out: '+text)
            time.sleep(.01)
        reader.join(2)
        report=json.loads((out/'report.json').read_text())
        expected=1 if case in ('enable_failure','reset_failure','startup_interrupt') else 0
        assert process.returncode==expected,(case,''.join(transcript),report)
        if case in ('preflight_only','preflight_interrupt','enable_failure'):
            assert report['auto_reset']['requested'] is False,report
        elif case=='reset_failure':assert not report['auto_reset']['ok'],report
        elif case=='startup_interrupt':
            # Native homing has always latched interruption as an inhibited
            # home. Do not restart a partially interrupted motion in cleanup.
            assert report['auto_reset']['reason']=='homing_inhibited',report
            assert not report['auto_reset']['requested'] and not report['auto_reset']['ok'],report
            assert report['outcome']=='fault' and report['policy_commands']==0,report
            assert all(row['disabled'] for row in report['motor_cleanup']),report
        else:assert report['auto_reset']['ok'] and report['outcome']=='aborted',report
        events=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
        shutdown=next(e['monotonic'] for e in events if e['kind']=='shutdown_started')
        commands=[json.loads(l) for l in (out/'commands.jsonl').read_text().splitlines()]
        assert not any(row['monotonic']>=shutdown for row in commands)
        assert '大写 D' not in ''.join(transcript)
        if case=='ctrl_c_pending':assert report['discarded_responses']>=1
        return dict(case=case,passed=True,hardware_used=False,output=str(out))
    finally:
        if process.poll() is None:process.kill();process.wait()
        os.close(master)


if __name__=='__main__':
    results=[run(case) for case in ('ctrl_c','ctrl_c_pending','repeated_interrupt','sigterm','sighup',
                                   'preflight_interrupt','preflight_only','enable_failure','reset_failure','startup_interrupt')]
    (ROOT/'test-results/interrupt_loop_report.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))
