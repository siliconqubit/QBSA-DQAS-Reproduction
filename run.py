"""Run from the extracted project root. See README.md for supported settings."""
import argparse,os,json
from pathlib import Path
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from qbsa.bench import suite,settings,dump
from qbsa.vqe import vqe_run

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('vqe','suite','wsn','plot'):
        s=sub.add_parser(cmd)
        s.add_argument('--out',type=Path,default=Path('outputs')/cmd)
        if cmd=='plot': continue
        s.add_argument('--preset',choices=['check','pilot','extended'],default='pilot')
        s.add_argument('--seed',type=int,default=42)
        s.add_argument('--iterations',type=int,default=300)
        s.add_argument('--config',type=Path,help='JSON object overriding Settings fields')
        if cmd=='wsn':
            s.add_argument('--network',default='figure',help='figure, random, or id,role,x,y CSV')
            s.add_argument('--qubits',type=int,default=7)
            s.add_argument('--epsilon',type=float,default=.1)
            s.add_argument('--clusters',type=int,default=5)
            s.add_argument('--shots',type=int,default=128)
            s.add_argument('--qaoa-layers',type=int,default=2)
            continue
        s.add_argument('--paths',type=int,default=8)
        s.add_argument('--initial',choices=['zero','hf'],default='zero')
        s.add_argument('--qaoa-cost',choices=['diagonal','full'],default='diagonal')
        s.add_argument('--aggressive',action='store_true')
        if cmd=='suite':
            s.add_argument('--seeds',type=int,nargs='+')
            s.add_argument('--workers',type=int,default=1)
            s.add_argument('--which',choices=['all','fig5','hardware'],default='all')
        else:
            s.add_argument('--molecule',choices=['H2','LiH','BeH2'],default='H2')
            s.add_argument('--device',default='ideal')
            s.add_argument('--eval-device')
            s.add_argument('--method',choices=['qbsa','sa','dqas','random','hea','qaoa','rtqaoa'],default='qbsa')
            s.add_argument('--layers',type=int,default=2)
    a=p.parse_args()
    if a.cmd=='plot':
        from qbsa.plots import figures
        figures(a.out);return
    import torch
    torch.set_num_threads(1)
    opts=json.loads(a.config.read_text()) if a.config else {}
    if a.iterations<0: p.error('--iterations must be nonnegative')
    if hasattr(a,'paths') and a.paths<1:p.error('--paths must be positive')
    if a.cmd=='suite':
        seeds=a.seeds or [a.seed]
        if len(seeds)!=len(set(seeds)):p.error('Use different seeds for independent trials')
        rows=suite(a.out,a.preset,seeds,a.workers,a.iterations,a.paths,a.initial,opts,a.which,a.qaoa_cost,a.aggressive)
        print(f'{len(rows)} groups written to {a.out}/summary.csv');return
    if a.cmd=='wsn':
        from qbsa.routing import run_wsn
        result=run_wsn(a,opts)
        print(json.dumps(result['summary'],indent=2));return
    cfg=settings(a.preset,{'H2':4,'LiH':6,'BeH2':8}[a.molecule])
    for k,v in opts.items():
        if not hasattr(cfg,k): p.error(f'Unknown configuration key {k}')
        setattr(cfg,k,v)
    cfg.validate()
    result=vqe_run(a.molecule,a.device,a.eval_device or a.device,a.method,cfg,a.seed,a.iterations,a.paths,
                   a.initial,a.layers,a.qaoa_cost,a.aggressive)
    dump(a.out/'vqe.json',result)
    print(json.dumps({k:result[k] for k in ('before','after')},indent=2))

if __name__=='__main__': main()
