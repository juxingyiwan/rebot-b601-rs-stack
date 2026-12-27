import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from live_display import RerunDisplay
from runtime_config import load_profile, episode_argv, validate_display_options
from wire import JOINTS
from lerobot.utils import rerun_visualization as backend


class DisplayTests(unittest.TestCase):
    def test_display_rate_limits_backend_without_blocking_publish(self):
        calls=[]
        def log(**kwargs):calls.append(time.monotonic())
        images=[np.zeros((224,224,3),np.uint8)]*2
        with patch.object(backend,'init_rerun'),patch.object(backend,'log_rerun_data',log),patch.object(backend,'shutdown_rerun'):
            display=RerunDisplay('test',ip='127.0.0.1',port=9876)
            try:
                start=time.monotonic()
                while time.monotonic()-start < .32:
                    display.publish(images,np.zeros(7))
                    time.sleep(.01)
                before_close=list(calls)
            finally:stats=display.close()
        self.assertGreaterEqual(len(before_close),2)
        self.assertTrue(all(b-a >= .09 for a,b in zip(before_close,before_close[1:])))
        self.assertGreater(stats['dropped'],0)
        self.assertTrue(stats['worker_stopped'])

    def test_launcher_default_and_lerobot_style_override(self):
        launcher = ROOT/'scripts/run_client.py'
        if not launcher.is_file():
            self.skipTest('Standalone run_client.py wrapper is excluded from this pure-B601 package')
        for flags,expected in [([],True),(['--display_data=false'],False),(['--display-data','true'],True)]:
            result=subprocess.run([sys.executable,str(launcher),'--print-config',*flags],
                                  check=True,capture_output=True,text=True)
            config=json.loads(result.stdout)
            self.assertIs(config['profile']['display_data'],expected)
            a=config['argv'];self.assertEqual(a[a.index('--display-data')+1],str(expected).lower())

    def test_remote_destination_forwarded_and_validated(self):
        c=dict(load_profile(),display_ip='127.0.0.1',display_port=9876)
        validate_display_options(c);a=episode_argv(c,'trial')
        self.assertEqual(a[a.index('--display-ip')+1],'127.0.0.1')
        self.assertEqual(a[a.index('--display-port')+1],'9876')
        for invalid in [dict(display_ip='host'),dict(display_port=0),dict(display_port=65536),dict(display_data='false')]:
            with self.assertRaises(ValueError):validate_display_options(invalid)

    def test_headless_local_display_has_clear_error(self):
        with patch.dict(os.environ,{},clear=True),patch.object(backend,'init_rerun') as init:
            with self.assertRaisesRegex(RuntimeError,'desktop terminal'):RerunDisplay('test')
            init.assert_not_called()

    def test_latest_frame_queue_is_bounded_and_targets_keep_physical_units(self):
        entered=threading.Event();release=threading.Event();calls=[]
        def log(**kwargs):
            calls.append(kwargs)
            if len(calls)==1:entered.set();release.wait(3)
        images=[np.zeros((224,224,3),np.uint8),np.full((224,224,3),17,np.uint8)]
        with patch.object(backend,'init_rerun') as init,patch.object(backend,'log_rerun_data',log),patch.object(backend,'shutdown_rerun') as shutdown:
            display=RerunDisplay('test',ip='127.0.0.1',port=9876)
            try:
                display.publish(images,np.zeros(7));self.assertTrue(entered.wait(2))
                t=time.monotonic()
                for i in range(200):
                    action={j+'.pos':float(i+k) for k,j in enumerate(JOINTS)}
                    display.publish(images,np.arange(7)+i,action)
                self.assertLess(time.monotonic()-t,.5)
                self.assertEqual(display.dropped,199)
            finally:release.set();stats=display.close()
            self.assertEqual(len(calls),2);self.assertIsNone(calls[0]['action'])
            final=calls[-1]
            self.assertIs(final['observation']['images.top'],images[0])
            self.assertIs(final['observation']['images.wrist'],images[1])
            for k,j in enumerate(JOINTS):
                self.assertEqual(final['observation'][j+'.pos'],199+k)
                self.assertEqual(final['action'][j+'.pos'],199+k)
            self.assertTrue(stats['worker_stopped']);self.assertIsNone(stats['error'])
            init.assert_called_once_with(session_name='test',ip='127.0.0.1',port=9876)
            shutdown.assert_called_once()

    def test_viewer_logging_failure_stays_out_of_control_thread(self):
        failed=threading.Event()
        def log(**kwargs):failed.set();raise RuntimeError('injected viewer failure')
        with patch.object(backend,'init_rerun'),patch.object(backend,'log_rerun_data',log),patch.object(backend,'shutdown_rerun'):
            display=RerunDisplay('test',ip='127.0.0.1',port=9876)
            images=[np.zeros((224,224,3),np.uint8)]*2
            display.publish(images,np.zeros(7));self.assertTrue(failed.wait(2))
            stats=display.close()
            self.assertIn('injected viewer failure',stats['error'])
            # Neither a late publish nor close raises into the control loop.
            display.publish(images,np.zeros(7))
            self.assertTrue(stats['worker_stopped'])


if __name__=='__main__':unittest.main()
