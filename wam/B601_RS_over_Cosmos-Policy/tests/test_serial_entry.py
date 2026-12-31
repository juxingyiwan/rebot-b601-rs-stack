import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class SerialEntryTests(unittest.TestCase):
    def _make_config_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg_dir = Path(tmp.name)
        (cfg_dir / 'tasks').mkdir(parents=True)
        base = json.loads((ROOT / 'tests/fixtures/real_v0.test.json').read_text())
        (cfg_dir / 'tasks/closed_top_drawer.json').write_text(json.dumps(base))
        return str(cfg_dir)

    def test_shell_defaults_and_display_override_precedence(self):
        cfg_dir=self._make_config_dir()
        cases=[({},[],True),({'DISPLAY_DATA':'false'},[],False),
               ({'DISPLAY_DATA':'false'},['--display_data=true'],True),
               ({},['--display_data=false'],False)]
        for extra_env,flags,expected in cases:
            with self.subTest(extra_env=extra_env,flags=flags):
                env=dict(os.environ,B601_CONFIG_DIR=cfg_dir);env.pop('DISPLAY_DATA',None);env.update(extra_env)
                r=subprocess.run(['bash',str(ROOT.joinpath('compat/run_episode_native.sh')),'drawer','--print-config',*flags],
                                 capture_output=True,text=True,env=env,check=True)
                data=json.loads(r.stdout);a=data['argv']
                self.assertEqual(data['profile']['execution_mode'],'serial')
                self.assertEqual(a[a.index('--execution-mode')+1],'serial')
                self.assertIs(data['profile']['display_data'],expected)
                self.assertEqual(a[a.index('--display-data')+1],str(expected).lower())

    def test_async_rejected_before_creating_rollout(self):
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/'unused'
            r=subprocess.run([sys.executable,str(ROOT/'compat/client/episode.py'),'--preflight',
                              '--execution-mode','async','--output',str(output)],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)
            self.assertIn('invalid choice',r.stderr)
            self.assertFalse(output.exists())

    def test_startup_shell_defaults_and_explicit_override(self):
        cfg_dir=self._make_config_dir()
        for flags,expected,speed in [([],True,60.),(['--startup_home=false'],False,60.),
                                     (['--startup_gripper_speed_deg_s=30'],True,30.)]:
            env=dict(os.environ,B601_CONFIG_DIR=cfg_dir);env.pop('STARTUP_HOME',None);env.pop('STARTUP_GRIPPER_SPEED_DEG_S',None)
            r=subprocess.run(['bash',str(ROOT.joinpath('compat/run_episode_native.sh')),'drawer','--print-config',*flags],
                             capture_output=True,text=True,env=env,check=True)
            data=json.loads(r.stdout);a=data['argv']
            self.assertIs(data['profile']['startup_home'],expected)
            self.assertEqual(a[a.index('--startup-home')+1],str(expected).lower())
            self.assertEqual(float(a[a.index('--startup-gripper-speed-deg-s')+1]),speed)

    def test_no_async_shell_at_project_root(self):
        self.assertFalse((ROOT/'run_episode_async_fast.sh').exists())


if __name__=='__main__':unittest.main()
