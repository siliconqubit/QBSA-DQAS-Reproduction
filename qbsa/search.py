"""Algorithm 1; QNodes use analytic, batched Pauli-Z measurements."""
from dataclasses import dataclass,asdict
from functools import lru_cache
import math
import numpy as np
from scipy.special import xlogy
import torch
from torch import nn
import pennylane as qml
from .circuit import instantiate,nparams,zero,evolve,draw_errors,pool

@dataclass
class Settings:
    steps:int=12
    slots:int=24
    batch:int=5
    pairs:int=48
    bins:int=16
    noise_paths:int=12
    pst_shots:int=256
    heads:int=2
    width:int=3
    rank:int=3
    qlayers:int=2
    lr:float=.012
    stability:float=.02
    w1:float=1.
    w2:float=1.
    t0:float=1.6
    tend:float=.4
    att_temp:float=1.
    dropout:float=.05
    order:str='figure'
    estimator:str='score'
    finalists:int=4

    def validate(self):
        positive=('steps','slots','batch','pairs','bins','noise_paths','pst_shots','heads','width','rank','qlayers','lr','t0','tend','att_temp','finalists')
        if any(getattr(self,k)<=0 for k in positive) or self.bins<2: raise ValueError('Positive sizes, temperatures and at least two bins required')
        if self.order not in ('figure','equation') or self.estimator not in ('score','straight'): raise ValueError('Unknown circuit order or gradient estimator')

@lru_cache(maxsize=64)
def feature_node(n,position,order):
    dev=qml.device('default.qubit',wires=n)
    @qml.qnode(dev,interface='torch',diff_method='backprop')
    def node(x,weights):
        def chain():
            for i in range(n-1): qml.CNOT([i,i+1])
        if position:
            for i in range(n): qml.Hadamard(i)
            for layer in weights:
                for i in range(n):
                    y,z=layer[0,i]*x[...,i],layer[1,i]*x[...,i]
                    if order=='figure':
                        qml.RY(y,i); qml.RZ(z,i)
                    else:
                        qml.RZ(z,i); qml.RY(y,i)
                chain()
        else:
            for i in range(n):
                rx,rz=weights[0,i]*x[...,i],x[...,i]**2
                if order=='figure':
                    qml.RX(rx,i); qml.RZ(rz,i)
                else:
                    qml.RZ(rz,i); qml.RX(rx,i)
            chain()
            for i in range(n): qml.RY(weights[1,i]*x[...,i],i)
            chain()
        return tuple(qml.expval(qml.PauliZ(i)) for i in range(n))
    return node

def qfeatures(x,w,position,order):
    return torch.stack(feature_node(x.shape[-1],position,order)(x,w),dim=-1).to(x.dtype)

class Encoder(nn.Module):
    def __init__(self,cfg,choices,method):
        super().__init__()
        self.s,self.method=cfg,method
        D,C,K,H,W=cfg.slots,choices,cfg.rank,cfg.heads,cfg.width
        if method=='dqas':
            self.logits=nn.Parameter(torch.randn(D,C)*.1)
            return
        self.p=nn.Parameter(torch.randn(D,1,K)*.16)
        self.q=nn.Parameter(torch.randn(D,K,C)*.16)
        angles=torch.arange(D)[:,None]/10000**(2*(torch.arange(C)//2)/C)
        self.register_buffer('pe',torch.where(torch.arange(C)%2==0,angles.sin(),angles.cos()))
        self.qkv=nn.ModuleList(nn.Linear(C,3*W) for _ in range(H))
        self.out=nn.Linear(W*H,C)
        self.norm1,self.norm2=nn.LayerNorm(C),nn.LayerNorm(C)
        self.down,self.up=nn.Linear(C,W),nn.Linear(W,C)
        self.drop=nn.Dropout(cfg.dropout)
        if method=='qbsa':
            self.feature=nn.Parameter(.3+torch.randn(H,2,W)*.25)
            self.phase=nn.Parameter(torch.rand(H)*math.pi)
            self.feed=nn.Parameter(.4+torch.randn(cfg.qlayers,2,W)*.25)

    def forward(self):
        if self.method=='dqas': return self.logits
        a=(self.p@self.q).squeeze(1)
        x=(a@a.T)@a+self.pe
        heads=[]
        for h,project in enumerate(self.qkv):
            q,k,v=project(x).chunk(3,dim=-1)
            if self.method=='qbsa':
                q,k=qfeatures(torch.cat([q,k]),self.feature[h],False,self.s.order).chunk(2)
                interference=self.s.heads*q.norm(dim=1)[:,None]*k.norm(dim=1)*self.phase[h].cos()
                sim=q@k.T+interference
            else: sim=q@k.T
            att=(sim/(math.sqrt(self.s.width)*self.s.att_temp)).softmax(-1)
            heads.append(att@v)
        mid=self.norm1(x+self.out(torch.cat(heads,dim=1)))
        z=self.down(mid)
        z=qfeatures(z,self.feed,True,self.s.order) if self.method=='qbsa' else torch.nn.functional.gelu(z)
        return self.norm2(mid+self.drop(self.up(z)))

def haar_kl(overlaps,n,bins):
    counts=np.histogram(np.clip(overlaps,0,1),bins=bins,range=(0,1))[0]
    p=counts/counts.sum()
    # Integrated Haar bin mass, evaluated in log space even for many qubits.
    edges=np.linspace(0,1,bins+1)
    with np.errstate(divide='ignore'):
        survival=(2**n-1)*np.log1p(-edges)
    logmass=survival[:-1]+np.log(-np.expm1(np.diff(survival)))
    return float((xlogy(p,p)-p*logmass).sum()/np.log(2))

def metrics(gates,model,s,rng,mult=1):
    n=model.n
    pairs=s.pairs*mult
    def angles(count):
        return rng.uniform(-np.pi,np.pi,(count,nparams(gates)))
    a,b=angles(pairs),angles(pairs)
    if model.name=='ideal':
        va=evolve(zero(n,pairs),gates,a,n)
        vb=evolve(zero(n,pairs),gates,b,n)
        F=np.abs((va.conj()*vb).sum(-1))**2
        pst=1.
    else:
        # Operational noisy overlap: average return probability for U(b)† U(a).
        # Group trajectories by independent angle pair. Chunk to bound peak memory.
        paths=s.noise_paths
        def echo(x,y):
            batch=len(x)
            v=evolve(zero(n,batch),gates,x,n,draw_errors(gates,model,batch,rng))
            v=evolve(v,gates,y,n,draw_errors(gates[::-1],model,batch,rng),True)
            return (np.abs(v)**2)@model.zero_weights
        chunk=max(1,65536//(2**n*paths))
        F=np.concatenate([echo(a[i:i+chunk].repeat(paths,0),b[i:i+chunk].repeat(paths,0)).reshape(-1,paths).mean(1)
                          for i in range(0,pairs,chunk)])
        shots=s.pst_shots*mult
        x=angles(1)
        hits=0
        for start in range(0,shots,256):
            size=min(256,shots-start)
            prob=echo(np.repeat(x,size,0),np.repeat(x,size,0))
            hits+=np.sum(rng.random(size)<np.clip(prob,0,1))
        pst=float(hits/shots)
    kl=haar_kl(F,n,s.bins)
    return kl,pst,s.w1*kl+s.w2*(1-pst)

def search(n,model,cfg,method,task,seed):
    cfg.validate()
    ops=pool(n,model.edges,task)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    enc=Encoder(cfg,len(ops),method)
    opt=torch.optim.Adam(enc.parameters(),lr=cfg.lr)
    prev=None
    trace,observed=[],{}
    for step in range(cfg.steps):
        temp=cfg.t0*(cfg.tend/cfg.t0)**(step/max(cfg.steps-1,1))
        logits=enc()
        noise=-torch.empty((cfg.batch,*logits.shape)).exponential_().log()
        soft=((logits+noise)/temp).softmax(-1)
        ids=soft.argmax(-1)
        hard=torch.nn.functional.one_hot(ids,len(ops)).to(logits.dtype)
        choices=hard if cfg.estimator=='score' else hard+(soft-soft.detach())
        logp=(choices*logits.log_softmax(-1)).sum((-1,-2))
        batch=[]
        for row in ids.tolist():
            kl,pst,c=metrics(instantiate([ops[i] for i in row]),model,cfg,rng)
            batch.append((kl,pst,c))
            key=tuple(row)
            observed[key]=min(c,observed.get(key,float('inf')))
        stab=(logits-prev).abs().max() if prev is not None else logits.new_tensor(0)
        cost=logits.new_tensor([v[2] for v in batch])
        loss=(cost.detach()*logp).mean()+cfg.stability*stab
        opt.zero_grad(); loss.backward(); opt.step()
        prev=logits.detach()
        trace.append(dict(step=step+1,temperature=temp,loss=float(loss.detach()),stability=float(stab.detach()),
                          mean_kl=float(np.mean([x[0] for x in batch])),mean_pst=float(np.mean([x[1] for x in batch])),
                          mean_cost=float(cost.mean()),min_cost=float(cost.min())))
    enc.eval()
    with torch.no_grad(): mode=tuple(enc().argmax(-1).tolist())
    shortlist=list(dict.fromkeys([mode]+sorted(observed,key=observed.get)[:cfg.finalists]))
    scored=[]
    for row in shortlist:
        g=instantiate([ops[i] for i in row])
        kl,pst,c=metrics(g,model,cfg,rng,2)
        scored.append((c,kl,pst,row))
    c,kl,pst,row=min(scored)
    return instantiate([ops[i] for i in row]),dict(settings=asdict(cfg),method=method,seed=seed,training=trace,
            finalists=[dict(cost=o,kl=k,pst=p,choices=list(r)) for o,k,p,r in scored],pool=ops,
            choices=row,validation_cost=c,validation_kl=kl,validation_pst=pst)
