import json,os,subprocess,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runtime_config import load_profile,episode_argv,validate_execution_horizon

class HorizonTests(unittest.TestCase):
    def test_prefix_default_and_full_chunk_override(self):
        c=load_profile();a=episode_argv(c,'unused')
        self.assertEqual(a[a.index('--execution-horizon')+1],'8')
        c['execution_horizon']=16;a=episode_argv(c,'unused')
        self.assertEqual(a[a.index('--execution-horizon')+1],'16')
    def test_invalid_values(self):
        for v in [0,17,-1,8.5,True,'8',None]:
            with self.subTest(value=v),self.assertRaises(ValueError):
                validate_execution_horizon({'execution_horizon':v})
        for v in [1,8,16]:validate_execution_horizon({'execution_horizon':v})
    def test_shell_environment_and_cli_precedence(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            cfg_dir=Path(td);(cfg_dir/'tasks').mkdir()
            (cfg_dir/'tasks/closed_top_drawer.json').write_text(json.dumps(load_profile()))
            for value,flags,wanted in [(None,[],8),('4',[],4),('4',['--execution-horizon=16'],16)]:
                env=dict(os.environ,B601_CONFIG_DIR=str(cfg_dir));env.pop('EXECUTION_HORIZON',None)
                if value:env['EXECUTION_HORIZON']=value
                p=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'drawer','--print-config',*flags],
                                 capture_output=True,text=True,env=env,check=True)
                d=json.loads(p.stdout);a=d['argv']
                self.assertEqual(d['profile']['execution_horizon'],wanted)
                self.assertEqual(a[a.index('--execution-horizon')+1],str(wanted))
                self.assertIn('--preflight',a)
    def test_invalid_cli_rejected_before_hardware(self):
        for v in ['0','17','8.5']:
            p=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'drawer','--print-config',
                              '--execution-horizon='+v],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)

if __name__=='__main__':unittest.main()
