"""Run independent architecture trials and produce auditable figures 5–7 / Table I."""
from pathlib import Path
import json, hashlib, sys, platform, time, csv
from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .vqe import vqe_run,molecular,score
from .circuit import Gate
from .noise import Profile,DATA
from .search import Settings

DEVICES=['fez','kingston','marrakesh','pittsburgh','torino']
MOLECULES=['H2','LiH','BeH2']

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)

def csvout(p,rows):
    if rows:
        with Path(p).open('w',newline='',encoding='utf-8') as file:
            w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def settings(preset,n):
    if preset=='check': return Settings(steps=2,slots=3*n,batch=2,pairs=8,bins=6,noise_paths=2,pst_shots=24,finalists=1)
    if preset=='pilot': return Settings(steps=5,slots=5*n,batch=3,pairs=20,bins=12,noise_paths=4,pst_shots=96,finalists=2)
    if preset=='extended': return Settings(steps=60,slots=6*n,batch=12,pairs=192,bins=48,noise_paths=32,pst_shots=1024,finalists=6)
    raise ValueError(preset)

def fingerprint():
    root=Path(__file__).parent
    paths=[root/f for f in ('bench.py','vqe.py','circuit.py','noise.py','search.py')]+sorted(DATA.glob('*.json'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()[:14]

def job(spec):
    import torch
    torch.set_num_threads(1)
    folder,mol,dev,method,layers,seed,preset,iterations,paths,initial,opts,qaoa_cost,aggressive,source=spec
    cfg=settings(preset,{'H2':4,'LiH':6,'BeH2':8}[mol])
    for k,v in opts.items():
        if k not in asdict(cfg): raise ValueError(f'Unknown setting {k}')
        setattr(cfg,k,v)
    cfg.validate()
    signature=json.dumps([spec[1:],asdict(cfg)],sort_keys=True)
    key=hashlib.sha256(signature.encode()).hexdigest()[:14]
    path=Path(folder)/'trials'/f'{mol}_{dev}_{method}_{layers}_{seed}_{key}.json'
    if path.exists():
        r=json.loads(path.read_text())
        if r['signature']==signature:return str(path)
    start=time.perf_counter()
    r=vqe_run(mol,dev,dev,method,cfg,seed,iterations,paths,initial,layers,qaoa_cost,aggressive)
    r.update(wall_seconds=time.perf_counter()-start,source_fingerprint=source,signature=signature)
    if dev=='ideal' and method=='qbsa':
        # Freeze BOTH architecture and fitted angles for transfer in Fig 6.
        m,H=molecular(mol,'fez')
        em=Profile('fez',m['n'])
        g=[Gate(z['name'],tuple(z['wires']),z['param'],z['scale'],z['angle']) for z in r['gates']]
        r['frozen_fez']=score(g,np.array(r['theta']),em,int(r['initial_bitstring'],2),m,H)
    dump(path,r)
    return str(path)

def wilson(hits,n):
    z=1.95996398454;p=hits/n;d=1+z*z/n
    mid=(p+z*z/(2*n))/d
    w=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,mid-w),min(1,mid+w)

def aggregate(folder,files):
    groups=defaultdict(list)
    for p in files:
        r=json.loads(Path(p).read_text())
        g=(r['molecule'],r['method'],r['layers'],r['search_device'],r['evaluation_device'])
        groups[g].append((r['before'],r['after']))
        if 'frozen_fez' in r:groups[(*g[:4],'fez-frozen')].append((r['frozen_fez'],None))
    out=[]
    for (mol,method,layers,sm,em),vs in sorted(groups.items()):
        before=[a for a,b in vs];after=[b for a,b in vs if b is not None]
        n=len(vs);hits=sum(x['hit'] for x in before);lo,hi=wilson(hits,n)
        def ratio(key):
            tot=sum(z[key] for z in before)
            return 100*sum(z[key] for z in after)/tot if after and tot else None
        out.append(dict(molecule=mol,method=method,layers=layers,search_device=sm,eval_device=em,n=n,
                    hits=hits,accuracy=hits/n,ci95_lo=lo,ci95_hi=hi,mean_delta_E=np.mean([z['delta_E'] for z in before]),
                    mean_sector_probability=np.mean([z['sector_probability'] for z in before]),
                    after_hits=sum(z['hit'] for z in after) if after else None,
                    accuracy_ratio_pct=ratio('hit'),gate_ratio_pct=ratio('gates'),depth_ratio_pct=ratio('depth')))
    csvout(Path(folder)/'summary.csv',out)
    return out

def suite(folder,preset,seeds,workers=1,iterations=300,paths=8,initial='zero',opts=None,which='all',
          qaoa_cost='diagonal',aggressive=False):
    source=fingerprint()
    combos=[]
    if which in ('all','fig5'):
        combos.extend(('H2','ideal',m,1) for m in ['qbsa','sa','dqas','random'])
        combos.extend(('H2','ideal',m,l) for m in ['hea','qaoa','rtqaoa'] for l in range(1,6))
    if which in ('all','hardware'):
        combos.extend((m,d,'qbsa',1) for m in MOLECULES for d in ['ideal']+DEVICES)
    specs=[(str(folder),*c,int(seed),preset,iterations,paths,initial,opts or {},qaoa_cost,aggressive,source)
           for c in dict.fromkeys(combos) for seed in seeds]
    manifest=dict(preset=preset,seeds=seeds,iterations=iterations,paths=paths,initial=initial,overrides=opts or {},
                  qaoa_cost=qaoa_cost,aggressive=aggressive,source_fingerprint=source,python=sys.version,
                  platform=platform.platform(),versions={p:version(p) for p in ['torch','pennylane','numpy','scipy']})
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if workers>1:
        with ProcessPoolExecutor(workers) as ex: files=list(ex.map(job,specs,chunksize=1))
    else: files=list(map(job,specs))
    manifest['files']=[str(Path(p).relative_to(folder)) for p in files]
    dump(folder/'manifest.json',manifest)
    return aggregate(folder,files)
