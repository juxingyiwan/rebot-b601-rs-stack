import sys,unittest,json,tempfile,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime_config import load_profile,episode_argv
class ProfileTests(unittest.TestCase):
    def test_accepted_configuration_and_cli(self):
        c=load_profile();a=episode_argv(c,'trial')
        for flag,value in (('--denoising-steps','5'),('--execution-mode','serial'),('--endpoint',c['endpoint'])):
            self.assertEqual(a[a.index(flag)+1],value)
        self.assertNotIn('--disable-action-filters',a);self.assertIn('--compress-requests',a)
        self.assertEqual(a[-2:],['--output','trial'])
    def test_accidental_baseline_change_is_rejected(self):
        c=load_profile();c['denoising_steps']=1
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.json';p.write_text(json.dumps(c))
            with self.assertRaises(ValueError):load_profile(p)
    def test_preflight_replaces_execute(self):
        a=episode_argv(load_profile(),'trial',preflight=True)
        self.assertIn('--preflight',a);self.assertNotIn('--execute',a)
    def test_async_profile_and_direct_argv_are_rejected(self):
        c=load_profile();c['execution_mode']='async'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'mode.json';p.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'must be serial'):load_profile(p)
        with self.assertRaisesRegex(ValueError,'must be serial'):episode_argv(c,'trial')
    def test_serial_command_has_no_async_options(self):
        a=episode_argv(load_profile(),'trial')
        for flag in ('--prefetch-after-actions','--async-alignment','--alignment-corridor-deg'):
            self.assertNotIn(flag,a)
    def test_unknown_execution_mode_is_rejected(self):
        c=load_profile();c['execution_mode']='typo'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad_mode.json';p.write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError,'execution_mode'):load_profile(p)
    def test_startup_defaults_and_disabled_override(self):
        c=load_profile();a=episode_argv(c,'trial')
        self.assertEqual(a[a.index('--startup-home')+1],'true')
        self.assertEqual(float(a[a.index('--startup-gripper-speed-deg-s')+1]),60.)
        c['startup_home']=False;a=episode_argv(c,'trial')
        self.assertEqual(a[a.index('--startup-home')+1],'false')
    def test_invalid_startup_settings_rejected_before_launch(self):
        for key,value in [('startup_home','false'),('startup_gripper_speed_deg_s',0),
                          ('startup_gripper_speed_deg_s',float('nan'))]:
            c=load_profile();c[key]=value
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'invalid.json';p.write_text(json.dumps(c))
                with self.assertRaisesRegex(ValueError,'startup'):load_profile(p)
    def test_duration_bounds_in_config_and_episode_command(self):
        c=load_profile()
        for value in (1,50,120,121,300,3600):
            c['duration']=value;a=episode_argv(c,'trial')
            self.assertEqual(a[a.index('--duration')+1],str(value))
            with tempfile.TemporaryDirectory() as directory:
                p=Path(directory)/'valid.json';p.write_text(json.dumps(c))
                self.assertEqual(load_profile(p)['duration'],value)
        for value in (0,-1,1.5,True,'50',None):
            with self.subTest(value=value):
                c['duration']=value
                with self.assertRaisesRegex(ValueError,'duration'):episode_argv(c,'trial')
                with tempfile.TemporaryDirectory() as directory:
                    p=Path(directory)/'invalid.json';p.write_text(json.dumps(c))
                    with self.assertRaisesRegex(ValueError,'duration'):load_profile(p)

    def test_episode_accepts_long_duration_before_operator_terminal_gate(self):
        # DEVNULL guarantees no operator TTY: execution stops before opening hardware.
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'not_created'
            for value in ('121','300','3600'):
                result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'compat/client/episode.py'),
                    '--execute','--duration',value,'--output',str(output)],stdin=subprocess.DEVNULL,
                    capture_output=True,text=True,timeout=30)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('on-site operator terminal',result.stderr)
                self.assertFalse(output.exists())
            for value in ('0','-1','nan','inf'):
                result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'compat/client/episode.py'),
                    '--execute','--duration',value,'--output',str(output)],stdin=subprocess.DEVNULL,
                    capture_output=True,text=True,timeout=30)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('duration must be finite and at least 1 second',result.stderr)
                self.assertFalse(output.exists())

    def test_sanitized_example_profile_placeholder_fails_closed(self):
        example=Path(__file__).resolve().parents[1]/'configs/real_v0.example.json'
        with self.assertRaisesRegex(ValueError,'loopback HTTP'):
            load_profile(example,require_model=False)

    def test_loopback_validation_accepts_localhost_and_rejects_remote(self):
        c=load_profile()
        for good in ('http://localhost:1','http://127.0.0.1:1'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'ok.json';p.write_text(json.dumps({**c,'endpoint':good}))
                self.assertEqual(load_profile(p)['endpoint'],good)
        for bad in ('http://example.com:1','https://localhost:1','http://localhost','http://<HOST>:<PORT>'):
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'bad.json';p.write_text(json.dumps({**c,'endpoint':bad}))
                with self.assertRaisesRegex(ValueError,'loopback HTTP'):
                    load_profile(p)

if __name__=='__main__':unittest.main()
