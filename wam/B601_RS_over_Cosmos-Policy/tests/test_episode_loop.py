import sys
from pathlib import Path
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))
(PROJECT_ROOT/'test-results').mkdir(exist_ok=True)
"""Run the CLI state machine against FAKE motors/cameras only, through a PTY."""
import json
import os
from pathlib import Path
import pty
import subprocess
import sys
import threading
import time


def fake_child(case,output):
    import types
    import numpy as np
    import episode
    if case in ('rerun_display','rerun_failure'):
        import rerun as rr
        from lerobot.utils import rerun_visualization as backend
        def init_display(**kwargs):
            rr.init('b601_fake_control_display',spawn=False)
            rr.save(str(Path(output)/'display_test.rrd'))
        backend.init_rerun=init_display
        if case=='rerun_failure':
            def fail_display(**kwargs):raise RuntimeError('INJECTED viewer failure')
            backend.log_rerun_data=fail_display
    from lerobot_robot_seeed_b601 import SeeedB601RSFollowerConfig
    from wire import JOINTS
    global_model={'position':np.zeros(7),'enabled':set(),'reset_calls':0,'startup_calls':0,'shutdown_calls':0}
    if case in ('nonzero_start','native_startup_rejected'):
        global_model['position']=np.array([20.,30.,40.,10.,10.,20.,30.])
    if case=='negative_gripper_start':
        global_model['position'][6]=-2.3731327056884766
    class Motor:
        def __init__(self,name):self.name=name
        def robstride_get_param_i8(self,*args):return 0
        def enable(self):
            if case=='enable_failure' and self.name=='gripper':raise RuntimeError('INJECTED enable failure')
            global_model['enabled'].add(self.name)
        def disable(self):global_model['enabled'].discard(self.name)
        def robstride_set_active_report(self,*args):pass
        def get_state(self):return types.SimpleNamespace(arbitration_id=0)
    class Hardware:
        def __init__(self):
            self.config=SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE')
            self.robot=types.SimpleNamespace(motors={n:Motor(n) for n in JOINTS},send_action=self.send,
                                             is_connected=True,disconnect=self.disconnect,
                                             config=self.config,safe_zero=self.safe_zero)
        def safe_zero(self,exit_on_complete=True):
            import logging
            from shutdown import DRIVER_LOGGER
            assert exit_on_complete is False
            assert len(global_model['enabled'])==7
            phase=getattr(self.robot,'_b601_home_phase','startup')
            if phase=='shutdown':global_model.pop('pending_reference',None)
            global_model[phase+'_calls']+=1
            print('SIM_'+phase.upper()+'_HOME',flush=True)
            if case=='native_startup_rejected' and phase=='startup':
                raise RuntimeError('INJECTED native startup failure')
            if case=='native_shutdown_rejected' and phase=='shutdown':
                raise RuntimeError('INJECTED native shutdown failure')
            if case=='startup_interrupt':time.sleep(1)
            if case=='startup_native_failure':
                logging.getLogger(DRIVER_LOGGER).error('INJECTED native homing failure');return
            global_model['position'][:6]=0
            if global_model['position'][6]>180:global_model['position'][6]=170
            logging.getLogger(DRIVER_LOGGER).info('safe_zero done.')
        def send(self,command):
            if case=='control_stall' and calls>=2 and not global_model.get('stall_injected'):
                global_model['stall_injected']=True
                time.sleep(.17)
            if case=='native_temperature_fault' and calls>=2:
                from feedback import MotorFeedbackError
                self.robot._motor_fault_reason='shoulder_lift: motor temperature 6537.6°C'
                raise MotorFeedbackError(self.robot._motor_fault_reason)
            q=np.array([command[n+'.pos']*self.config.joint_directions[n] for n in JOINTS])
            limits=np.array([self.config.joint_limits[n] for n in JOINTS])
            q=np.clip(q,*limits.T)
            if global_model['enabled']:global_model['position']=q
            return {n+'.pos':float(v) for n,v in zip(JOINTS,q)}
        def close(self):pass
        def disconnect(self):
            import logging
            from shutdown import DRIVER_LOGGER
            global_model['reset_calls']+=1
            assert len(global_model['enabled'])==7,'Motors disabled before reset'
            print('SIM_RESET_STARTED',flush=True)
            assert getattr(self.robot,'_skip_safe_zero_on_disconnect',False), 'Cleanup must not re-home'
            if case=='repeated_interrupt':time.sleep(.4)
            global_model['position'][:6]=0
            if case=='reset_failure':logging.getLogger(DRIVER_LOGGER).error('safe_zero during disconnect failed.')
            else:logging.getLogger(DRIVER_LOGGER).info('safe_zero done.')
            for motor in self.robot.motors.values():motor.disable()
            self.robot.is_connected=False
    class Monitor:
        def __init__(self,robot):
            self.robot=robot;self.error=None;robot._feedback_monitor=self
        def snapshot(self):
            if case=='feedback_temperature_fault' and calls>=2:
                from feedback import MotorFeedbackError
                self.error='shoulder_lift: motor temperature 6537.6°C'
                raise MotorFeedbackError(self.error)
            position=global_model['position'].copy()
            if case=='response_drift' and 'pending_reference' in global_model:
                position=global_model['pending_reference'].copy()
                position[1]+=3.
            return position,{'feedback_age_max':.001,'temperature_max':30}
        refresh_disabled=snapshot
        def close(self):pass
    class Camera:
        def __init__(self,*args,record_immediately=True):self.recording=record_immediately
        def start_recording(self,started=None,deadline=None):self.recording=True;return time.monotonic() if started is None else started
        def stop_recording(self,stopped=None):self.recording=False
        def snapshot(self):
            if case=='smooth_camera_fault' and global_model['position'][1]>.001:
                from capture import CameraRecovering
                raise CameraRecovering('INJECTED camera gap during smoothed motion')
            return [np.zeros((224,224,3),np.uint8)]*2,dict(captured_at=time.time(),captured_monotonic=time.monotonic(),camera_grab_skew_seconds=0,recorded=self.recording,index=0 if self.recording else -1)
        def close(self):pass
    calls=0
    if case.startswith('network_retry_') or case in ('network_drop','network_deadline'):
        import client,gzip,requests
        from wire import SCHEMA
        from unittest.mock import patch
        logical_ids=[];attempts={};payloads={}
        def post(url,data,**kwargs):
            body=json.loads(gzip.decompress(data));rid=body['request_id']
            if rid not in logical_ids:logical_ids.append(rid);attempts[rid]=0;payloads[rid]=data
            assert payloads[rid]==data,'Retry changed observation or request identity'
            attempts[rid]+=1
            if len(logical_ids)==2 and attempts[rid]<=2:
                if case=='network_deadline':
                    time.sleep(.2)
                    return types.SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:{},close=lambda:None)
                print('SIM_NETWORK_RETRY',flush=True)
                raise requests.ReadTimeout('INJECTED lost HTTP reply')
            state=np.array(body['proprio']);raw=state*np.array([1,1,-1,-1,-1,1,1/6]);raw[1]+=.5
            actions=np.tile(raw,(16,1))
            reply=dict(schema=SCHEMA,request_id=rid,model_sha256=client.MODEL_SHA,
                       denoising_steps=5,actions=actions.tolist(),inference_seconds=.001)
            return types.SimpleNamespace(status_code=200,raise_for_status=lambda:None,json=lambda:reply,close=lambda:None)
        client.transport_session=lambda:types.SimpleNamespace(post=post)
        real_query=client.query
    def query(*args,**kwargs):
        nonlocal calls
        calls+=1
        if case.startswith('network_retry_') or case in ('network_drop','network_deadline'):
            if case=='network_deadline' and calls>1:
                import request_lifecycle
                request_lifecycle.REQUEST_TIMEOUT_SECONDS=.05
            return real_query(*args,**kwargs)
        if case=='preflight_interrupt':
            print('SIM_PREFLIGHT_QUERY',flush=True);time.sleep(1)
        if case=='ctrl_c_pending' and calls>1:
            print('SIM_PENDING_QUERY',flush=True);time.sleep(.8)
        else:time.sleep(.25)
        if calls==2 and case!='startup_disabled':
            if case.endswith('_robot_init'):
                from robot_init import sample_plan,DEFAULTS
                expected=sample_plan(SeeedB601RSFollowerConfig(port='FAKE_NO_HARDWARE'),dict(DEFAULTS,robot_init=True,robot_init_radius_rad=.1))['target_physical_deg']
                np.testing.assert_allclose(args[1]['proprio'],expected,atol=1e-9)
            elif case=='native_startup_rejected':
                np.testing.assert_array_equal(args[1]['proprio'],[20.,30.,40.,10.,10.,20.,30.])
            else:np.testing.assert_array_equal(args[1]['proprio'],np.zeros(7))
            assert global_model['startup_calls']==1,'Policy request preceded startup homing'
        if case=='inference_fault' and calls>1:raise RuntimeError('INJECTED offline inference failure')
        if case=='response_expired' and calls>1:time.sleep(2.05)
        if case=='response_drift' and calls>1:
            global_model['pending_reference']=np.array(args[1]['proprio']).copy()
        raw=global_model['position']*np.array([1,1,-1,-1,-1,1,1/6])
        raw[1]+=.5
        actions=np.tile(raw,(16,1))
        if case in ('native_sequence','rerun_display','rerun_failure','smooth_sequence','smooth_interrupt','smooth_pause'):
            actions=np.column_stack([np.linspace(0,8,16),np.linspace(42,56,16),
                np.linspace(-36,-51,16),np.linspace(21,33,16),np.linspace(-12,-21,16),
                np.linspace(18,20,16),np.linspace(21.5,24.3,16)])
        if case.startswith('horizon8'):
            actions=np.tile(raw,(16,1));actions[:8,1]+=np.arange(8)*.2
            actions[8:,1]=80.  # Deliberately distinct tail; must never be sent.
        return actions,dict(inference_seconds=.25,client_seconds=.25,actions=actions.tolist())
    episode.ReadOnlyHardware=Hardware;episode.FeedbackMonitor=Monitor;episode.CameraRecorder=Camera;episode.query=query
    sys.argv=['episode.py','--execute','--duration','10','--output',output]
    if case in ('rerun_display','rerun_failure'):
        sys.argv+=['--display_data=true','--display_ip=127.0.0.1','--display_port=9876']
    if case=='preflight_only':sys.argv=['episode.py','--preflight','--output',output]
    if case=='ctrl_c_pending':sys.argv+=['--execution-mode','serial']
    if case=='control_stall':sys.argv+=['--duration','2']
    if case=='startup_disabled':sys.argv+=['--startup-home=false']
    if case.startswith('network_retry_'):sys.argv+=['--duration','1','--compress-requests','--disable-action-filters']
    if case in ('network_drop','network_deadline'):sys.argv+=['--compress-requests']
    sys.argv+=['--smooth-actions=false','--execution-horizon=16']
    if case in ('network_drop','network_deadline','response_expired','response_drift'):
        sys.argv+=['--smooth-actions=true','--execution-horizon=8']
    if case.startswith('smooth_') or case=='network_retry_smooth_success':
        sys.argv+=['--smooth-actions=true','--disable-action-filters','--duration','8']
    if 'horizon8' in case:
        sys.argv+=['--smooth-actions=true','--execution-horizon=8','--disable-action-filters','--duration','3']
    if case=='smooth_endpoint_fault':
        original_smoother=episode.ChunkSmoother
        class CorruptEndpoint(original_smoother):
            def step(self,dt):
                command,info=super().step(dt)
                if info['chunk_complete']:
                    command=command.copy();command[1]+=1.
                return command,info
        episode.ChunkSmoother=CorruptEndpoint
    try:episode.main()
    finally:
        assert not global_model['enabled'],'Mock motors were not released'
        expected=0 if case in ('preflight_interrupt','preflight_only','enable_failure',
                              'native_temperature_fault','feedback_temperature_fault') else 1
        assert global_model['reset_calls']==expected,'Wrong number of driver reset calls'
        expected_home=0 if case in ('preflight_interrupt','preflight_only','enable_failure','startup_disabled') else 1
        assert global_model['startup_calls']==expected_home,'Wrong number of startup homing calls'
        (Path(output)/'SIMULATED_HARDWARE_ONLY').write_text('No real motor or camera was opened')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='child':return fake_child(sys.argv[2],sys.argv[3])
    reports=[]
    for case in ('pause_success','nonzero_start','negative_gripper_start','native_sequence','inference_fault','rerun_display','rerun_failure','startup_disabled','startup_native_failure','native_startup_rejected','native_shutdown_rejected'):
        directory=PROJECT_ROOT/'test-results'/('simulation_'+case+'_'+str(time.time_ns()))
        master,slave=pty.openpty()
        process=subprocess.Popen([sys.executable,'-u',__file__,'child',case,str(directory)],stdin=slave,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        os.close(slave)
        lines=[]
        while True:
            line=process.stdout.readline();lines.append(line)
            if '开始普通' in line or (case in ('startup_native_failure','native_startup_rejected') and 'INJECTED' in line):break
            if process.poll() is not None:raise RuntimeError('Mock startup failed: '+''.join(lines))
        if case in ('pause_success','nonzero_start','negative_gripper_start','native_sequence','rerun_display','rerun_failure','startup_disabled'):
            time.sleep(.35);os.write(master,b'p');time.sleep(.35);os.write(master,b'p')
            time.sleep(1.15);os.write(master,b's')
        if case in ('native_startup_rejected','native_shutdown_rejected'):
            time.sleep(1.5);os.write(master,b's')
        tail,_=process.communicate(timeout=15);os.close(master)
        report=json.loads((directory/'report.json').read_text())
        events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines()]
        if case in ('pause_success','nonzero_start','negative_gripper_start','native_sequence','rerun_display','rerun_failure','startup_disabled'):
            assert report['outcome']=='success' and report['policy_commands']>0,report
            assert any(e['kind']=='resume' for e in events),events
            assert process.returncode==0
            if case=='nonzero_start':
                assert report['before_startup_home_physical']==[20.,30.,40.,10.,10.,20.,30.]
                assert report['initial_physical']==[0.]*7
            if case=='negative_gripper_start':
                assert report['before_startup_home_physical'][6]==-2.3731327056884766
                assert report['initial_physical']==[0.]*7
            if case!='startup_disabled':
                assert report['startup_home']['ok'] and not report['startup_home']['calibration_written']
            if case in ('native_sequence','rerun_display','rerun_failure'):
                import numpy as np
                commands=[json.loads(line) for line in (directory/'commands.jsonl').read_text().splitlines()]
                commands=[row for row in commands if row['phase']=='policy']
                for row in commands:
                    expected=json.loads((directory/f"query_{row['query_index']:05d}.json").read_text())['actions'][row['source_action_index']]
                    np.testing.assert_array_equal(row['executed_recorded_command'],expected)
                    np.testing.assert_allclose(row['driver_target_physical'],np.asarray(expected)*[1,1,-1,-1,-1,1,6],atol=1e-5,rtol=0)
                assert any(row['source_action_index']==15 for row in commands),'Full chunk was not sent'
                config=json.loads((directory/'config.json').read_text())
                assert config['target_execution']=='lerobot_native'
                assert config['client_target_speed_limit_enabled'] is False
                if case.startswith('rerun_'):
                    assert config['display_data'] is True
                    assert report['display']['worker_stopped'],report
                    if case=='rerun_display':
                        assert report['display']['logged']>0 and report['display']['error'] is None,report
                        assert (directory/'display_test.rrd').stat().st_size>1000
                    else:assert 'INJECTED viewer failure' in report['display']['error']
        elif case=='native_shutdown_rejected':
            assert report['outcome']=='fault' and report['policy_commands']>0 and process.returncode==1,report
        else:
            assert report['outcome']=='fault' and report['policy_commands']==0,report
            assert process.returncode==1
        assert len(report['motor_cleanup'])==7 and all(x['disabled'] for x in report['motor_cleanup'])
        assert not report.get('manual_recovery_required'),report
        if case not in ('native_shutdown_rejected','native_startup_rejected','startup_native_failure'):
            assert report['auto_reset']['ok'],report
        else:
            assert not report['auto_reset']['ok'],report
        reports.append(dict(case=case,passed=True,hardware_used=False,output=str(directory),policy_commands=report['policy_commands']))
    print(json.dumps(reports))


if __name__=='__main__':main()
