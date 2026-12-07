"""H2 only: rerun the three learned search methods with a larger budget at fixed gate depth."""
import argparse,os,sys,json,platform
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from qbsa.bench import job,aggregate,fingerprint,dump

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3);p.add_argument('--count',type=int,default=100)
    p.add_argument('--out',type=Path,default=Path('outputs/budget100'));a=p.parse_args()
    # Hold the main experiment's H2 depth fixed; only search & Monte Carlo budgets increase.
    opts={'slots':20,'bins':12}
    seeds=list(range(a.count));source=fingerprint()
    specs=[(str(a.out),'H2','ideal',m,1,s,'extended',300,8,'zero',opts,'diagonal',False,source)
           for s in seeds for m in ['dqas','sa','qbsa']]
    with ProcessPoolExecutor(a.workers) as pool:files=list(pool.map(job,specs,chunksize=1))
    aggregate(a.out,files)
    dump(a.out/'manifest.json',dict(seeds=seeds,preset='extended',overrides=opts,iterations=300,
        source_fingerprint=source,files=[str(Path(f).relative_to(a.out)) for f in files],
        python=sys.version,platform=platform.platform(),versions={k:version(k) for k in ('torch','pennylane','numpy','scipy')}))
if __name__=='__main__':main()
