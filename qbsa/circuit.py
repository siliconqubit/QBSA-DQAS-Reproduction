"""Small batch state-vector engine. Wire 0 is the most significant bit."""
from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np

@dataclass(frozen=True)
class Gate:
    name: str
    wires: tuple
    param: int = -1
    scale: float = 1.
    angle: float = 0.

    def at(self, theta):
        return self.angle if self.param < 0 else self.angle + self.scale * theta[..., self.param]

    def json(self):
        return asdict(self)

ROT = {'RX','RY','RZ','RZZ'}
SELF = {'X','H','CZ','CX','I'}

def depth(gates, n):
    times = [0]*n
    for g in gates:
        t = 1 + max(times[q] for q in g.wires)
        for q in g.wires:
            times[q] = t
    return max(times)

def pool(n, edges, task='vqe'):
    single, double = (['X','RX','RZ'],'CZ') if task=='vqe' else (['H','RX','RZ'],'RZZ')
    return [(k,(q,)) for q in range(n) for k in single] + [(double,tuple(e)) for e in edges]

def instantiate(names):
    out, p = [], 0
    for k,w in names:
        out.append(Gate(k,tuple(w),p if k in ROT else -1))
        p += int(k in ROT)
    return out

def nparams(gates):
    return 1 + max((g.param for g in gates), default=-1)

@lru_cache(maxsize=1024)
def mask(n,w):
    return (np.arange(2**n) >> (n-1-w)) & 1

@lru_cache(maxsize=4096)
def indices(n,w):
    return np.arange(2**n) ^ (1 << (n-1-w))

def pauli(v, name, wires, n):
    q = wires[0]
    if name=='X': return v[...,indices(n,q)]
    if name=='Y': return v[...,indices(n,q)] * (1j*(2*mask(n,q)-1))
    if name=='Z': return v*(1-2*mask(n,q))
    if name=='ZZ': return v*(1-2*(mask(n,q)^mask(n,wires[1])))
    raise ValueError(name)

def apply(v,g,theta,n,adjoint=False):
    k,w=g.name,g.wires
    if k in ROT:
        a=np.asarray(g.at(theta))[...,None] * (-.5 if adjoint else .5)
        return np.cos(a)*v - 1j*np.sin(a)*pauli(v,k[1:],w,n)
    if k=='I': return v
    if k=='X': return pauli(v,k,w,n)
    if k=='H': return (pauli(v,'X',w,n)+pauli(v,'Z',w,n))/np.sqrt(2)
    if k=='CZ': return v*(1-2*(mask(n,w[0]) & mask(n,w[1])))
    if k=='CX':
        idx=np.arange(2**n) ^ (mask(n,w[0]) << (n-1-w[1]))
        return v[...,idx]
    if k in ('S','SDG'):
        sign=(1 if k=='S' else -1)*(-1 if adjoint else 1)
        return v*np.where(mask(n,w[0]),1j*sign,1)
    raise ValueError(k)

def zero(n, batch=1, initial=0):
    v=np.zeros((batch,2**n),complex)
    v[:,initial]=1.
    return v

def draw_errors(gates,model,batch,rng):
    """Uniform nonidentity Pauli with probability (d+1)/d * average gate infidelity."""
    out=[]
    for g in gates:
        d=2**len(g.wires)
        p=model.gate_error(g)*(d+1)/d
        hits=np.flatnonzero(rng.random(batch)<p) if p else []
        codes=rng.integers(1,d*d,size=len(hits))
        out.append([(np.asarray(hits)[codes==code],int(code)) for code in np.unique(codes)])
    return out

def noisy(v,g,errors,n):
    if not errors: return v
    v=v.copy()
    for rows,code in errors:
        a=v[rows]
        for q in g.wires:
            digit=code%4
            if digit: a=pauli(a,'IXYZ'[digit],(q,),n)
            code//=4
        v[rows]=a
    return v

def evolve(v,gates,theta,n,errors=None,inverse=False):
    seq=reversed(gates) if inverse else gates
    for j,g in enumerate(seq):
        v=apply(v,g,theta,n,inverse)
        if errors is not None: v=noisy(v,g,errors[j],n)
    return v

def commute(a,b):
    shared=set(a.wires)&set(b.wires)
    if not shared: return True
    diagonal={'CZ','RZZ','RZ','S','SDG','I'}
    if a.name in diagonal and b.name in diagonal: return True
    if a.name==b.name and a.wires==b.wires: return True
    if a.name=='CX' or b.name=='CX':
        cx,other=(a,b) if a.name=='CX' else (b,a)
        return ((other.name in {'RZ','S','SDG'} and other.wires==(cx.wires[0],)) or
                (other.name in {'X','RX'} and other.wires==(cx.wires[1],)))
    return False

def simplify(gates,theta,aggressive=False,tol=1e-12):
    """Bound-angle compression. Move only across commuting gates. Fixed-point deletion/fusion."""
    fixed=[]
    for g in gates:
        k,a=g.name,float(g.at(theta))
        if aggressive and k in ('X','S','SDG'):
            k,a={'X':('RX',np.pi),'S':('RZ',np.pi/2),'SDG':('RZ',-np.pi/2)}[k]
        fixed.append(Gate(k,g.wires,angle=a))
    while True:
        out=[]
        for g in fixed:
            if g.name=='I' or (g.name in ROT and abs(np.sin(g.angle/2))<tol): continue
            for i in range(len(out)-1,-1,-1):
                a=out[i]
                if a.wires==g.wires and a.name==g.name and g.name in ROT:
                    angle=(a.angle+g.angle+np.pi)%(2*np.pi)-np.pi
                    if abs(angle)<tol: out.pop(i)
                    else: out[i]=Gate(g.name,g.wires,angle=angle)
                    break
                if a.wires==g.wires and ((a.name==g.name and g.name in SELF) or
                                          {a.name,g.name}=={'S','SDG'}):
                    out.pop(i)
                    break
                if not commute(a,g):
                    out.append(g)
                    break
            else: out.append(g)
        if len(out)==len(fixed): return out
        fixed=out
