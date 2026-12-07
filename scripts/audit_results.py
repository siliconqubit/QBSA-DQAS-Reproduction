"""Cross-check matched seeds, sensitivity to initialization/ordering, and routing assumptions."""
import argparse,sys,json,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import binomtest
from qbsa.bench import dump,csvout
from qbsa.noise import DATA,Profile
from qbsa.vqe import molecular
from qbsa.search import qfeatures

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,default=Path('outputs/study/main'))
    p.add_argument('--wsn',type=Path,default=Path('outputs/study/wsn'))
    p.add_argument('--out',type=Path,default=Path('outputs/study/diagnostics'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    trials=defaultdict(dict)
    manifest=json.loads((a.suite/'manifest.json').read_text())
    for path in manifest['files']:
        if Path(path).name.startswith('H2_ideal_'):
            r=json.loads((a.suite/path).read_text())
            if r['method'] in ('qbsa','dqas','sa','random'):
                trials[r['method']][r['seed']]=r['before']
    rows=[]
    for m in ('dqas','sa','random'):
        keys=sorted(trials['qbsa'].keys()&trials.get(m,{}).keys())
        if not keys:continue
        b=sum(trials['qbsa'][k]['hit']>trials[m][k]['hit'] for k in keys)
        c=sum(trials['qbsa'][k]['hit']<trials[m][k]['hit'] for k in keys)
        rows.append(dict(comparison='qbsa vs '+m,n_pairs=len(keys),qbsa_only=b,other_only=c,
                difference_pp=100*(b-c)/len(keys),mcnemar_exact_two_sided=float(binomtest(b,b+c).pvalue) if b+c else 1.))
    csvout(a.out/'paired_H2.csv',rows)
    h2=json.loads((DATA/'H2.json').read_text())
    thresholds=[]
    for method,records in trials.items():
        vals=np.array([r['delta_E'] for r in records.values()])
        en=np.array([r['energy'] for r in records.values()])
        thresholds.append(dict(method=method,n=len(vals),median_delta_E=float(np.median(vals)),
                           best_delta_E=float(vals.min()),hits_below_0p1=int(sum(vals<.1)),
                           hits_below_0p0016=int(sum(vals<.0016)),
                           within_1e_5_of_HF=int(sum(abs(en-h2['scf'])<1e-5)),
                           energy_below_HF_by_1e_6=int(sum(en<h2['scf']-1e-6))))
    csvout(a.out/'threshold_sensitivity_H2.csv',thresholds)
    sanity={}
    for m in ['H2','LiH','BeH2']:
        d=json.loads((DATA/f'{m}.json').read_text())
        sanity[m]=dict(hf=d['scf'],fci=d['fci'],untrained_hf_error=abs(d['scf']-d['fci']))
    x=torch.tensor([[.3,.7],[-.45,.9]],dtype=torch.float64)
    w=torch.tensor([[[.4,.6],[-.6,.3]],[[.65,.8],[.42,.75]]],dtype=torch.float64,requires_grad=True)
    for order in ('figure','equation'):
        z=qfeatures(x,w,True,order)
        g=torch.autograd.grad(z.sum(),w)[0]
        sanity['final_RZ_grad_'+order]=float(g[-1,1].abs().max())
    dump(a.out/'sanity.json',sanity)
    bounds=[]
    for name in ('H2','LiH','BeH2'):
        for device in ('fez','kingston','marrakesh','pittsburgh','torino'):
            mol,eff=molecular(name,device)
            gap=float(np.linalg.eigvalsh(eff.toarray())[0])-mol['fci']
            bounds.append(dict(molecule=name,device=device,
                  min_measured_energy_minus_FCI=gap,threshold_unreachable=gap>=.1,
                  max_assignment_error=float(Profile(device,mol['n']).readout.max())))
    csvout(a.out/'readout_bounds.csv',bounds)
    if (a.wsn/'wsn.json').exists():
        run=json.loads((a.wsn/'wsn.json').read_text())
        full=json.loads((a.wsn/'full_cluster_qubos.json').read_text())
        bounds=[]
        for i,part in enumerate(run['parts']):
            root=run['anchors'][str(i)];q=full[i]
            edges=q['variable_names'][:q['n_edge_bits']]
            incoming=sum(v.endswith('_'+str(root)) for v in edges)
            bounds.append(dict(cluster=i,nodes=len(part),edge_bits=len(edges),with_slack=q['n_qubits'],
                    sink=root,required_inflow=len(part)-1,max_binary_inflow=incoming,
                    impossible_under_unit_supply=bool(incoming<len(part)-1)))
        csvout(a.out/'full_flow_bounds.csv',bounds)
if __name__=='__main__':main()
