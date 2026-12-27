"""Exercise Robot Init startup order and arrival failure with fake devices only."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


if __name__ == "__main__":
    if len(sys.argv)>1 and sys.argv[1]=='child':
        import numpy as np
        import episode
        from tests.test_episode_loop import fake_child
        original=episode.main
        case=sys.argv[2]
        failure=case=='unreached'
        output=sys.argv[3]
        def wrapped():
            sys.argv+=['--robot-init-radius-rad=.1','--duration=1',
                       '--robot-init-hold-seconds=.1','--robot-init-settle-timeout-s=.5']
            if failure:
                base=episode.FeedbackMonitor
                class StuckMonitor(base):
                    def snapshot(self):return np.zeros(7),dict(feedback_age_max=.001,temperature_max=30)
                    refresh_disabled=snapshot
                episode.FeedbackMonitor=StuckMonitor
            if case in ('drift','camera_fault','camera_stale','camera_slow'):
                camera_base=episode.CameraRecorder;monitor_base=episode.FeedbackMonitor
                gate={'started':False,'drift_pending':False}
                import robot_init
                move_base=robot_init.move_after_home
                def move(*a,**kw):
                    result=move_base(*a,**kw)
                    gate.update(started=True,drift_pending=case=='drift')
                    return result
                robot_init.move_after_home=move
                class GateCamera(camera_base):
                    def snapshot(self):
                        if gate['started'] and case=='camera_fault':raise RuntimeError('INJECTED camera fault after Robot Init')
                        if gate['started'] and case=='camera_slow':time.sleep(.2)
                        images,frame=super().snapshot()
                        if gate['started'] and case=='camera_stale':frame['captured_monotonic']=0.
                        return images,frame
                class GateMonitor(monitor_base):
                    def refresh_disabled(self):
                        state,status=super().refresh_disabled()
                        if gate['drift_pending']:
                            gate['drift_pending']=False;state=state.copy();state[0]+=3.
                        return state,status
                episode.CameraRecorder=GateCamera;episode.FeedbackMonitor=GateMonitor
            original()
        episode.main=wrapped
        fake_child('horizon8_robot_init',output)
    else:
        for case in ('success','unreached','drift','camera_fault','camera_stale','camera_slow','operator_q','stop_file'):
            output=Path(os.environ.get('B601_TEST_OUTPUT',str(ROOT/'test-results')))/('recording_'+case+'_'+str(time.time_ns()))
            master,slave=pty.openpty()
            try:
                child=subprocess.Popen([sys.executable,'-u',__file__,'child',case,str(output)],
                                       stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                os.close(slave)
                if case in ('operator_q','stop_file'):
                    deadline=time.monotonic()+15
                    while time.monotonic()<deadline:
                        path=output/'events.jsonl'
                        if path.exists() and 'robot_init_started' in path.read_text():break
                        if child.poll() is not None:raise AssertionError(child.stdout.read())
                        time.sleep(.01)
                    else:raise AssertionError('Initialization did not start')
                    if case=='operator_q':os.write(master,b'q')
                    else:(output/'STOP').write_text('stop initialization')
                text,_=child.communicate(timeout=25)
            finally:
                if 'child' in locals() and child.poll() is None:child.kill();child.wait()
                os.close(master)
            failure=case not in ('success','operator_q','stop_file')
            assert child.returncode==(1 if failure else 0),text
            assert (output/'report.json').exists(),text
            report=json.loads((output/'report.json').read_text())
            config=json.loads((output/'config.json').read_text())
            events=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
            kinds=[row['kind'] for row in events]
            assert report['auto_reset']['ok'],report
            if case!='success':
                assert not report['robot_init']['ok'],report
                assert report['policy_commands']==0,report
                assert not report['robot_init']['policy_ready'],report
                assert 'recording_started' not in kinds and 'robot_init_ready' not in kinds,kinds
                if case=='unreached':assert 'recording_requested' not in kinds,kinds
                if case in ('operator_q','stop_file'):
                    assert report['outcome']=='aborted',report
                    assert 'robot_init_operator_stop' in kinds,kinds
            else:
                assert report['policy_commands']>0,report
                assert kinds.index('robot_init_completed')<kinds.index('robot_init_ready')<kinds.index('recording_requested')<kinds.index('recording_started')<kinds.index('chunk_accepted'),kinds
                assert report['robot_init']['policy_ready'],report
                assert report['recording']['start_monotonic']>=report['robot_init']['completed_monotonic'],report
                # Targets remain at the perturbation pose while the first policy request is pending.
                rows=[json.loads(line) for line in (output/'commands.jsonl').read_text().splitlines()]
                import numpy as np
                target=report['robot_init']['target_physical_deg']
                held=0
                for row in rows:
                    if row['phase']=='policy':break
                    np.testing.assert_allclose(row['driver_target_physical'],target,atol=1e-5)
                    held+=1
                assert held>0
            print(json.dumps(dict(case=case,passed=True,hardware_used=False,output=str(output))))
