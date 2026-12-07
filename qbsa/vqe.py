import json
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from .noise import DATA,Profile
from .circuit import (Gate,ROT,apply,pauli,zero,noisy,draw_errors,nparams,
                      simplify,depth,instantiate,pool,mask)
from .search import search

I=np.eye(2,dtype=complex)
P={'I':I,'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}

@lru_cache(maxsize=64)
def molecular(name,device):
    mol=json.loads((DATA/f'{name}.json').read_text())
    model=Profile(device,mol['n'])
    H=np.zeros((2**model.n,)*2,complex)
    for word,c in mol['terms'].items():
        term=1.
        for k,(p10,p01) in zip(word,model.readout):
            # Independent assignment errors after ideal Pauli measurement basis change.
            factor=I if k=='I' else (1-p10-p01)*P[k]+(p01-p10)*I
            term=np.kron(term,factor)
        H+=c*term
    return mol,csr_matrix(H)

def h_action(v,h):
    if isinstance(h,np.ndarray) and h.ndim==1: return v*h
    return (h@v.T).T

def energy_grad(gates,theta,n,initial,h,errors,batch):
    v=zero(n,batch,initial)
    forward=[]
    for g,err in zip(gates,errors):
        v=apply(v,g,theta,n)
        forward.append(v)
        v=noisy(v,g,err,n)
    adj=h_action(v,h)
    E=np.vdot(v,adj).real/batch
    grad=np.zeros_like(theta)
    for g,after,err in zip(gates[::-1],forward[::-1],errors[::-1]):
        adj=noisy(adj,g,err,n)  # Every sampled Pauli string is Hermitian.
        if g.param>=0:
            deriv=-.5j*g.scale*pauli(after,g.name[1:],g.wires,n)
            grad[g.param]+=2*np.vdot(adj,deriv).real/batch
        adj=apply(adj,g,theta,n,adjoint=True)
    return float(E),grad

def train(gates,h,model,initial,seed,iterations=300,lr=.1,paths=16,bounds=None):
    rng=np.random.default_rng(seed)
    batch=1 if model.name=='ideal' else paths
    theta=rng.uniform(-np.pi,np.pi,nparams(gates))
    if bounds is not None: theta=rng.uniform(0,bounds)
    errors=draw_errors(gates,model,batch,rng)
    m,v=np.zeros_like(theta),np.zeros_like(theta)
    best=np.inf
    history=[]
    for t in range(iterations+1):
        E,grad=energy_grad(gates,theta,model.n,initial,h,errors,batch)
        history.append(E)
        if E<best: best,best_theta=E,theta.copy()
        if len(theta)==0 or t==iterations: break
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        theta-=lr*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
        if bounds is not None: theta=np.clip(theta,0,bounds)
    return best_theta,history

def conjugate(rho,func):
    # Apply U along columns, then conjugate the operation on rows.
    left=func(rho.T).T
    return func(left.conj()).conj()

def exact_density(gates,theta,model,initial):
    n=model.n
    rho=np.zeros((2**n,2**n),complex); rho[initial,initial]=1
    for g in gates:
        rho=conjugate(rho,lambda v:apply(v,g,theta,n))
        d=2**len(g.wires)
        # Full Pauli twirl on the gate support; p_mix=d/(d-1)*mean infidelity.
        p=model.gate_error(g)*d/(d-1)
        if p:
            twirl=rho
            for q in g.wires:
                twirl=(twirl+sum(conjugate(twirl,lambda v,k=k:pauli(v,k,(q,),n)) for k in 'XYZ'))/4
            rho=(1-p)*rho+p*twirl
    return rho

def score(gates,theta,model,initial,mol,H):
    rho=exact_density(gates,theta,model,initial)
    e=float(H.multiply(rho.T).sum().real)
    sector=np.ones(2**model.n,dtype=bool)
    for s in (0,1):
        sector &= sum(mask(model.n,i) for i in range(s,model.n,2))==mol['electrons']//2
    diff=abs(e-mol['fci'])
    return dict(energy=e,fci=mol['fci'],delta_E=diff,hit=int(diff<.1),
                sector_probability=float(rho.diagonal().real[sector].sum()),
                gates=len(gates),depth=depth(gates,model.n))

def pauli_layer(word,k,gamma):
    wires=[i for i,s in enumerate(word) if s!='I']
    if not wires:return []
    basis=[]
    for q in wires:
        if word[q]=='Y': basis.append(Gate('SDG',(q,)))
        if word[q] in 'XY': basis.append(Gate('H',(q,)))
    undo=[Gate('S' if g.name=='SDG' else g.name,g.wires) for g in reversed(basis)]
    ladder=[Gate('CX',(i,j)) for i,j in zip(wires,wires[1:])]
    return basis+ladder+[Gate('RZ',(wires[-1],),gamma,2*k)]+ladder[::-1]+undo

def fixed(method,layers,n,edges,terms,mode='diagonal'):
    if method=='hea':
        ops=[]
        for _ in range(layers):
            ops.extend((k,(q,)) for q in range(n) for k in ('RY','RZ'))
            ops.extend(('CZ',e) for e in edges)
        return instantiate(ops),None
    # H preparation belongs to this ansatz, so always run from vacuum.
    gates=[Gate('H',(q,)) for q in range(n)]
    ordered=sorted(terms.items(),key=lambda kv:-sum(s!='I' for s in kv[0]))
    for l in range(layers):
        fresh=set(range(n)) if l==0 and method=='rtqaoa' else set()
        for word,c in ordered:
            if mode=='diagonal' and ('X' in word or 'Y' in word):continue
            for g in pauli_layer(word,c,2*l):
                # A leading CX acts trivially on an untouched |+> target.
                if g.name=='CX' and g.wires[1] in fresh: continue
                gates.append(g)
                fresh.difference_update(g.wires)
        gates.extend(Gate('RX',(q,),2*l+1,2.) for q in range(n))
    bounds=np.array([np.pi]*(2*(layers-1))+[2*np.pi]*2) if method=='rtqaoa' else None
    return gates,bounds

def vqe_run(molecule,search_device,eval_device,method,cfg,seed,iterations,paths,initial='zero',
            layers=2,qaoa_cost='diagonal',aggressive=False,trained_search=None):
    mol,H=molecular(molecule,eval_device)
    n=mol['n']; sm,em=Profile(search_device,n),Profile(eval_device,n)
    details={}; bounds=None
    if method in ('qbsa','dqas','sa'):
        gates,details=trained_search or search(n,sm,cfg,method,'vqe',seed)
    elif method=='random':
        ops=pool(n,sm.edges)
        rng=np.random.default_rng(seed)
        gates=instantiate([ops[i] for i in rng.integers(len(ops),size=cfg.slots)])
    else: gates,bounds=fixed(method,layers,n,sm.edges,mol['terms'],qaoa_cost)
    init=0 if initial=='zero' or method in ('qaoa','rtqaoa') else (2**mol['electrons']-1)<<(n-mol['electrons'])
    if eval_device!='ideal' and method in ('qaoa','rtqaoa'):
        raise ValueError('Molecular QAOA comparison is defined for ideal Fig. 5; route nonlocal CX before hardware simulation.')
    theta,history=train(gates,H,em,init,seed+1000003,iterations,.1,paths,bounds)
    compact=simplify(gates,theta,aggressive)
    a=score(gates,theta,em,init,mol,H); b=score(compact,np.array([]),em,init,mol,H)
    return dict(molecule=molecule,search_device=search_device,evaluation_device=eval_device,method=method,layers=layers,
                qaoa_cost=qaoa_cost,seed=seed,initial_bitstring=format(init,f'0{n}b'),iterations=iterations,
                noise_training_paths=paths,post_mode='aggressive' if aggressive else 'conservative',
                before=a,after=b,gates=[g.json() for g in gates],theta=theta.tolist(),energy_history=history,
                simplified=[g.json() for g in compact],search=details)
