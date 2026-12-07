"""Independently replay fitted circuits with calibrated native pulse and T1/T2 errors.
Usage: python scripts/aer_replay.py --suite outputs/study/main --seed 42 --out outputs/aer
"""
import os,sys,json,argparse
from functools import lru_cache
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.transpiler import Target
from qiskit_ibm_runtime import fake_provider
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_aer.noise.device import basic_device_gate_errors
from qbsa.noise import Profile
from qbsa.bench import DEVICES,MOLECULES,csvout,dump
from qbsa.vqe import molecular

@lru_cache(maxsize=16)
def backend(name,n):
    cls=getattr(fake_provider,'Fake'+name.title())
    original=cls().target
    wires=Profile(name,n).data['physical'][:n]
    local={p:i for i,p in enumerate(wires)}
    target=Target(num_qubits=n,dt=original.dt,qubit_properties=[original.qubit_properties[p] for p in wires])
    native=['rz','sx','x','cz','measure']
    for k in native:
        target.add_instruction(original.operation_from_name(k),{
            tuple(local[q] for q in qs):v for qs,v in original[k].items() if all(q in local for q in qs)})
    nm=NoiseModel()
    for gate,qargs,err in basic_device_gate_errors(target=target,thermal_relaxation=True):
        nm.add_quantum_error(err,gate,qargs)
    return AerSimulator(method='density_matrix',noise_model=nm,max_parallel_threads=1),target

def construct(n,gates,theta,initial):
    qc=QuantumCircuit(n)
    for q,val in enumerate(initial):
        if val=='1':qc.x(q)
    for g in gates:
        a=g['angle']+(g['scale']*theta[g['param']] if g['param']>=0 else 0)
        f=getattr(qc,{'SDG':'sdg','I':'id'}.get(g['name'],g['name'].lower()))
        if g['name'] in ['RX','RY','RZ','RZZ']:f(a,*g['wires'])
        else:f(*g['wires'])
    return qc

def density(qc,name,n):
    sim,target=backend(name,n)
    # All discovered entanglers already lie on the selected path. Disable remapping/optimizing echoes.
    native=transpile(qc,target=target,initial_layout=list(range(n)),optimization_level=0,
                     routing_method='none',seed_transpiler=1)
    counts=dict(native.count_ops());native.save_density_matrix()
    raw=np.asarray(sim.run(native,shots=1).result().data(0)['density_matrix'])
    # Qiskit outcome integers use wire 0 as least significant.
    rev=np.array([int(format(i,f'0{n}b')[::-1],2) for i in range(2**n)])
    return raw[np.ix_(rev,rev)],counts

def replay(trial):
    name,mol=trial['evaluation_device'],trial['molecule']
    m,H=molecular(mol,name);n=m['n'];pro=Profile(name,n)
    result={'molecule':mol,'device':name,'seed':trial['seed'],'fci':m['fci'],'snapshot':pro.data['snapshot']}
    for label,gs,th in [('before',trial['gates'],trial['theta']),('after',trial['simplified'],[])]:
        qc=construct(n,gs,th,trial['initial_bitstring'])
        rho,count=density(qc,name,n)
        e=float(H.multiply(rho.T).sum().real)
        # Compute true echo, without optimizing away U†U; preserve fixed noisy gates.
        u=construct(n,gs,th,'0'*n)
        echo=QuantumCircuit(n);echo.compose(u,inplace=True);echo.barrier();echo.compose(u.inverse(),inplace=True)
        r,_=density(echo,name,n)
        result.update({label+'_energy':e,label+'_error':abs(e-m['fci']),label+'_hit':int(abs(e-m['fci'])<.1),
                       label+'_pst_probability':float(r.diagonal().real@pro.zero_weights),
                       label+'_native_gate_count':sum(count.values()),label+'_main_energy':trial[label]['energy']})
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,default=Path('outputs/study/main'))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--out',type=Path,default=Path('outputs/aer'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    r=[]
    for d in DEVICES:
        for m in MOLECULES:
            refs=list((a.suite/'trials').glob(f'{m}_{d}_qbsa_1_{a.seed}_*.json'))
            if len(refs)!=1:raise ValueError(f'Expected one fit for {m}/{d}/{a.seed}, found {len(refs)}')
            r.append(replay(json.loads(refs[0].read_text())))
    csvout(a.out/'calibrated_replay.csv',r)
    print(f'{len(r)} source circuits replayed, before and after.')
if __name__=='__main__':main()
