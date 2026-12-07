"""Regenerate the study with one command; outputs stay separate from shipped evidence."""
from pathlib import Path
import argparse,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true',help='One seed, smaller budget, smoke test only')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--aer',action='store_true',help='Also replay 15 source circuits with the optional native noise model')
    p.add_argument('--out',type=Path,default=Path('outputs/study'))
    a=p.parse_args();out=a.out.resolve()
    def run(*args):subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)
    seeds=[42] if a.quick else list(range(100))
    preset='check' if a.quick else 'pilot'
    primary=out/'main';wsn=out/'wsn'
    run('run.py','suite','--preset',preset,'--seeds',*seeds,'--iterations',25 if a.quick else 300,
        '--workers',a.workers,'--out',primary)
    run('run.py','plot','--out',primary)
    run('run.py','wsn','--seed',42,'--preset',preset,'--iterations',8 if a.quick else 80,'--out',wsn)
    run('run.py','plot','--out',wsn)
    run('scripts/audit_results.py','--suite',primary,'--wsn',wsn,'--out',out/'diagnostics')
    if not a.quick:
        larger=out/'larger_search'
        run('run.py','suite','--which','fig5','--config','configs/larger_search.json','--seeds',*range(10),
            '--workers',a.workers,'--out',larger)
        run('run.py','plot','--out',larger)
        full=out/'full_pauli'
        run('run.py','suite','--which','fig5','--qaoa-cost','full','--seeds',*range(10),
            '--workers',a.workers,'--out',full)
        run('run.py','plot','--out',full)
        run('scripts/wsn_repeat.py','--out',out/'wsn_repeats')
        high=out/'budget100'
        run('scripts/search_budget.py','--workers',a.workers,'--out',high)
        run('scripts/audit_results.py','--suite',high,'--wsn',wsn,'--out',out/'budget_diagnostics')
    if a.aer:run('scripts/aer_replay.py','--suite',primary,'--seed',42,'--out',out/'aer')
if __name__=='__main__':main()
