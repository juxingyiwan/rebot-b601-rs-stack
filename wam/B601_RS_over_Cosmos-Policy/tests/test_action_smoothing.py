"""Numerical target bounds, endpoint preservation and launch validation; no motors."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import os
import subprocess
import tempfile
import unittest
import numpy as np
from action_smoothing import WaypointSmoother
from runtime_config import validate_smoothing_options, load_profile, episode_argv

ROOT=Path(__file__).resolve().parents[1]
DIRECTIONS=np.array([1,1,-1,-1,-1,1,6.])
LIMITS=np.array([[-180,180]]*6+[[0,180]])
V=np.array([20.]*6+[60.]); A=3*V

class SmoothingTests(unittest.TestCase):
    def test_uneven_ticks_extreme_targets_reversals_and_boundaries(self):
        rng=np.random.default_rng(20260920)
        raw=rng.uniform(-75,75,(32,7)); raw[:,6]=rng.uniform(-5,40,32)
        raw[3]=raw[2]  # duplicate must still complete
        smooth=WaypointSmoother(np.zeros(7),DIRECTIONS,LIMITS,V,A)
        prev=np.zeros(7);last_v=np.zeros(7);last_dt=1/30
        samples=0
        for target in raw:
            goal=np.clip(target*DIRECTIONS,*LIMITS.T);start=prev.copy()
            for _ in range(10000):
                dt=float(rng.uniform(.026,.065))
                command,info=smooth.step(target,dt);q=command*DIRECTIONS
                vel=(q-prev)/dt
                self.assertTrue(np.all(np.abs(vel)<=V+1e-8))
                # Adjacent secant velocities sample intervals of unequal length.
                self.assertTrue(np.all(np.abs(vel-last_v)/((dt+last_dt)/2)<=A+1e-7))
                self.assertTrue(np.all(np.abs(info['target_velocity_deg_s'])<=V+1e-8))
                self.assertTrue(np.all(np.abs(info['target_acceleration_deg_s2'])<=A+1e-8))
                self.assertTrue(np.all(q>=np.minimum(start,goal)-1e-8))
                self.assertTrue(np.all(q<=np.maximum(start,goal)+1e-8))
                prev=q;last_v=vel;last_dt=dt;samples+=1
                if info['waypoint_complete']:
                    np.testing.assert_allclose(q,goal,atol=1e-12)
                    np.testing.assert_array_equal(info['target_velocity_deg_s'],np.zeros(7))
                    np.testing.assert_array_equal(info['target_acceleration_deg_s2'],np.zeros(7))
                    break
            else:self.fail('Waypoint did not finish')
        self.assertGreater(samples,len(raw))

    def test_gripper_scale_is_applied_once(self):
        s=WaypointSmoother(np.zeros(7),DIRECTIONS,LIMITS,V,A)
        raw=np.array([0,0,-10,0,0,0,20.])
        for _ in range(300):
            q,info=s.step(raw,1/30)
            if info['waypoint_complete']:break
        np.testing.assert_allclose(q,raw)
        np.testing.assert_allclose(s.position,[0,0,10,0,0,0,120])

    def test_unfinished_target_cannot_be_replaced(self):
        s=WaypointSmoother(np.zeros(7),DIRECTIONS,LIMITS,V,A)
        s.step(np.ones(7)*10,1/30)
        with self.assertRaisesRegex(ValueError,'unfinished'):s.step(np.zeros(7),1/30)

    def test_invalid_parameters_and_deadline(self):
        for key,value in [('smooth_actions','true'),('arm_speed_deg_s',0),
                          ('arm_accel_deg_s2',float('nan')),('gripper_speed_deg_s',-1),
                          ('gripper_accel_deg_s2',float('inf')),
                          ('max_smoothing_time_ratio',.99),('max_smoothing_time_ratio',1.251)]:
            with self.subTest(key=key),self.assertRaises(ValueError):validate_smoothing_options({key:value})
        s=WaypointSmoother(np.zeros(7),DIRECTIONS,LIMITS,V,A)
        for dt in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):s.step(np.zeros(7),dt)
        cmd,_=s.step(np.zeros(7),.25)
        self.assertEqual(cmd.shape,(7,))
        with self.assertRaises(ValueError):s.step(np.full(7,float('nan')),1/30)

    def _make_config_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg_root = Path(tmp.name)
        (cfg_root / 'tasks').mkdir(parents=True)
        base = json.loads((ROOT / 'tests/fixtures/real_v0.test.json').read_text())
        for name, task in (
            ('grasp_cube_to_bowl', 'Grasp the cube to the bowl'),
            ('pick_pen', 'Grasp the pen to the box'),
            ('closed_top_drawer', 'Grasp the cube into the closed top drawer'),
        ):
            profile = dict(base, profile=name, task=task)
            (cfg_root / 'tasks' / f'{name}.json').write_text(json.dumps(profile, indent=2))
        return str(cfg_root)

    def test_launch_defaults_and_environment_cli_precedence(self):
        c=load_profile();args=episode_argv(c,'unused')
        self.assertEqual(args[args.index('--smooth-actions')+1],'false')
        cfg_dir=self._make_config_dir()
        env=dict(os.environ,B601_CONFIG_DIR=cfg_dir,SMOOTH_ACTIONS='false',ARM_SPEED_DEG_S='12')
        r=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'drawer','--print-config',
                          '--smooth-actions=true','--arm-speed-deg-s=15'],env=env,
                         capture_output=True,text=True,check=True)
        p=json.loads(r.stdout)['profile']
        self.assertIs(p['smooth_actions'],True);self.assertEqual(p['arm_speed_deg_s'],15)
        self.assertEqual(p['arm_accel_deg_s2'],c['arm_accel_deg_s2'])
        r=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'drawer','--print-config',
                          '--arm-speed-deg-s=nan'],env=env,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)

    def test_endpoint_preserving_entry_defaults_and_removed_cap(self):
        cfg_dir=self._make_config_dir()
        for task in ('cube','pen','drawer'):
            default_env=dict(os.environ,B601_CONFIG_DIR=cfg_dir);default_env.pop('SMOOTH_ACTIONS',None)
            result=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),task,'--print-config'],
                                  env=default_env,capture_output=True,text=True,check=True)
            self.assertFalse(json.loads(result.stdout)['profile']['smooth_actions'])
            env=dict(os.environ,B601_CONFIG_DIR=cfg_dir,SMOOTH_ACTIONS='true')
            result=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),task,'--print-config'],
                                  env=env,capture_output=True,text=True,check=True)
            resolved=json.loads(result.stdout)
            self.assertTrue(resolved['profile']['smooth_actions'])
            self.assertNotIn('max_smoothing_time_ratio',resolved['profile'])
            args=resolved['argv']
            self.assertEqual(args.count('--smooth-actions'),1)
            self.assertNotIn('--max-smoothing-time-ratio',args)
        result=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'cube','--print-config',
                               '--smooth-actions=false'],
                              env=env,capture_output=True,text=True,check=True)
        resolved=json.loads(result.stdout)['profile']
        self.assertFalse(resolved['smooth_actions'])
        for flags,extra_env in [(['--max-smoothing-time-ratio=1.25'],{}),
                                ([],{'MAX_SMOOTHING_TIME_RATIO':'1.25'})]:
            result=subprocess.run(['bash',str(ROOT/'compat/run_episode_native.sh'),'cube','--print-config',*flags],
                                  env=dict(env,**extra_env),capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
        with self.assertRaisesRegex(ValueError,'was removed'):
            validate_smoothing_options({'max_smoothing_time_ratio':1.25})

if __name__=='__main__':unittest.main()
