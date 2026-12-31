"""Replay stored observations only; never instantiate robot hardware."""
import argparse,json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from runtime_config import load_profile
from client import configure_transport,close_transport,query
def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=3)
    p.add_argument('--reference',type=Path,required=True,help='Path to saved replay_reference.npz')
    p.add_argument('--output',type=Path);a=p.parse_args()
    if not 1<=a.count<=20:raise ValueError('Count must be 1..20')
    c=load_profile();r=np.load(a.reference,allow_pickle=False)
    obs={k:r[k] for k in ('primary_image','wrist_image','proprio')};rows=[]
    configure_transport(persistent=True,compress=c['compress_requests'],steps=c['denoising_steps'])
    try:
        for i in range(a.count):
            actions,result=query(c['endpoint'],obs,time.time())
            row={k:v for k,v in result.items() if k!='actions'}
            row['actions_exact']=bool(np.array_equal(actions,r['actions']))
            row['max_abs_action_error']=float(np.max(np.abs(actions-r['actions'])))
            rows.append(row);print(json.dumps(row),flush=True)
            assert row['actions_exact'],'Replay action mismatch'
    finally:
        close_transport()
        if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
