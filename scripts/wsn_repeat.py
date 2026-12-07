"""Repeat the quantum/classical routing comparison on the same Figure 9 coordinates."""
import argparse,sys,os
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from argparse import Namespace
from qbsa.routing import run_wsn
from qbsa.bench import csvout
import json,tempfile

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
    parser.add_argument('--out',type=Path,default=Path('outputs/study/wsn_repeats'))
    parser.add_argument('--iterations',type=int,default=80)
    p=parser.parse_args()
    p.out.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(1)
    rows=[]
    for seed in p.seeds:
        with tempfile.TemporaryDirectory() as root:
            a=Namespace(network='figure',seed=seed,epsilon=.1,preset='pilot',qubits=7,clusters=5,shots=128,
                        iterations=p.iterations,qaoa_layers=2,out=Path(root))
            r=run_wsn(a,{})
            (p.out/f'seed_{seed}.json').write_text(json.dumps(r,separators=(',',':')))
        rows.extend(dict(seed=seed,method=m,total_energy=v['total_energy'],repairs=v['repaired'],
                    nontrivial=v['nontrivial'],all_connected=v['all_nodes_reach_bs']) for m,v in r['summary'].items())
    csvout(p.out/'summary.csv',rows)
if __name__=='__main__':main()
