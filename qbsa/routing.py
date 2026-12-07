"""WSN reconstruction: full sparse QUBO export plus a bounded state-vector solver.
The tractable routing policy is an explicit reconstruction choice, documented in README.
"""
import csv
from collections import defaultdict
from itertools import islice
from pathlib import Path
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.cluster.vq import kmeans2
from scipy.sparse.csgraph import laplacian
from .circuit import Gate,zero,evolve,mask,apply,pauli
from .vqe import train
from .noise import Profile,DATA
from .search import search
from .bench import settings,dump,csvout

def network(source,seed,eps):
    if source=='random':
        rng=np.random.default_rng(seed)
        xy=rng.uniform([0,0],[140,70],(109,2));xy[0]=[70,70]
        roles=['BS']+['CH']*8+['sensor']*100
    else:
        path=DATA/'wsn_fig9.csv' if source=='figure' else Path(source)
        with path.open(encoding='utf-8-sig') as f: rows=sorted(csv.DictReader(f),key=lambda r:int(r['id']))
        if [int(row['id']) for row in rows]!=list(range(len(rows))): raise ValueError('Need consecutive 0-based IDs')
        roles=[r['role'] for r in rows];xy=np.array([[float(r['x']),float(r['y'])] for r in rows])
    if roles.count('BS')!=1 or not set(roles)<={'BS','CH','sensor'}: raise ValueError('Need one BS, and sensor or CH labels')
    dist=cdist(xy,xy); adj=(dist<=25)&~np.eye(len(roles),dtype=bool)
    g=nx.from_numpy_array(adj)
    if not nx.is_connected(g): raise ValueError('Radius graph disconnected; global routing is infeasible')
    caps=np.array([{'sensor':100.,'CH':200.,'BS':np.inf}[r] for r in roles])
    return xy,roles,adj,eps*dist**2,caps

def partitions(adj,clusters,seed):
    if not 1<=clusters<len(adj):raise ValueError('Invalid cluster count')
    _,u=np.linalg.eigh(laplacian(adj.astype(float),normed=True))
    z=u[:,:clusters]
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    _,labels=kmeans2(z,clusters,minit='++',seed=seed,iter=100)
    # A cut may fragment a cluster. Split such components before constructing a backbone.
    graph=nx.from_numpy_array(adj)
    parts=[]
    for c in sorted(set(labels)):
        parts.extend(sorted((sorted(map(int,comp)) for comp in nx.connected_components(graph.subgraph(np.flatnonzero(labels==c)))),
                            key=lambda x:x[0]))
    return parts

def backbone(parts,adj,cost,cap,bs):
    membership={v:i for i,vs in enumerate(parts) for v in vs}
    graph=nx.DiGraph()
    graph.add_nodes_from(range(len(parts)))
    for a,b in zip(*np.where(adj)):
        i,j=membership[a],membership[b]
        if i==j or cost[a,b]>cap[a]: continue
        if (not graph.has_edge(i,j)) or graph[i][j]['weight']>cost[a,b]:
            graph.add_edge(i,j,weight=float(cost[a,b]),link=(int(a),int(b)))
    root=membership[bs]
    routes=nx.single_source_dijkstra_path(graph.reverse(copy=False),root,weight='weight')
    if len(routes)!=len(parts):raise ValueError('Capacity-feasible backbone cannot connect all components')
    anchors={root:bs}; links=[]
    for i,path in sorted(routes.items()):
        if i==root:continue
        link=graph[i][path[-2]]['link'];anchors[i]=link[0];links.append(link)
    return anchors,links

def sparse_qubo(edges,cost,caps,supply,resolution=.1):
    """Eq 23 in integer energy ticks. Positive scale below keeps any feasible optimum feasible.
    Export as offset + sum Q_ij x_i x_j for i<=j; includes bounded binary slack.
    """
    Q=defaultdict(float); constant=0.; m=len(edges); names=[f'e{a}_{b}' for a,b in edges]
    penalty=1.+sum(cost[a,b] for a,b in edges)
    def eq(weights,rhs):
        nonlocal constant
        constant+=penalty*rhs**2
        for i,x in weights.items():
            Q[i,i]+=penalty*(x*x-2*rhs*x)
            for j,y in weights.items():
                if j>i:Q[i,j]+=2*penalty*x*y
    for k,(a,b) in enumerate(edges):Q[k,k]+=float(cost[a,b])
    for i,balance in supply.items():
        inc={k:float(int(a==i)-int(b==i)) for k,(a,b) in enumerate(edges) if a==i or b==i}
        eq(inc,balance)
        if np.isinf(caps[i]): continue
        budget=int(np.floor(caps[i]/resolution+1e-12))
        used={k:int(np.ceil(cost[a,b]/resolution-1e-12)) for k,(a,b) in enumerate(edges) if a==i}
        if sum(used.values())<=budget: continue
        left,power=budget,1
        while left>0:
            value=min(left,power)
            used[len(names)]=value;names.append(f'slack_{i}_{power}')
            left-=value;power*=2
        eq(used,budget)
    return dict(variable_names=names,n_edge_bits=m,n_qubits=len(names),offset=float(constant),
                upper_triangular=[[int(i),int(j),float(x)] for (i,j),x in Q.items() if x],
                energy_tick=resolution,penalty=float(penalty),supply={int(i):int(v) for i,v in supply.items()})

def local_objective(edges,start,attached,cost):
    # Contract every already attached node into one sink; use one commodity.
    n=len(edges); bits=np.array([mask(n,i) for i in range(n)]).T
    vertices=sorted(set(a for a,b in edges)|{-1})
    incidence=np.zeros((len(vertices),n))
    for j,(a,b) in enumerate(edges):
        incidence[vertices.index(a),j]=1
        incidence[vertices.index(-1 if b in attached else b),j]=-1
    target=np.array([1 if v==start else -1 if v==-1 else 0 for v in vertices])
    imbalance=bits@incidence.T-target
    outgoing=np.array([sum(bits[:,i] for i,(a,b) in enumerate(edges) if a==v)
                       for v in vertices if v!=-1]).T
    # Pairwise penalty forbids multiple outgoing edges at any used vertex.
    violations=(imbalance**2).sum(1)+(outgoing*(outgoing-1)/2).sum(1)
    weights=np.array([cost[a,b] for a,b in edges])
    energies=bits@weights+(1+weights.sum())*violations
    return bits,energies,violations==0

def qaoa_distribution(diag,n,layers,seed,iterations):
    # Diagonal phase separator acts exactly; rescale to improve conditioning of Adam.
    scaled=(diag-diag.min())/max(np.ptp(diag),1e-12)*np.pi
    rng=np.random.default_rng(seed);theta=rng.uniform(.1,1.,(layers,2))
    m=np.zeros_like(theta);v=m.copy();best=np.inf
    mixers=[Gate('RX',(q,),0,2.) for q in range(n)]
    for t in range(iterations+1):
        state=np.ones((1,2**n),complex)/2**(n/2);history=[]
        for gamma,beta in theta:
            phase=np.exp(-1j*gamma*scaled)
            first=state*phase
            state=evolve(first,mixers,np.array([beta]),n)
            history.append((phase,first,state,beta))
        adj=state*scaled
        E=np.vdot(state,adj).real
        if E<best: best,probs=E,np.abs(state[0])**2
        grad=np.zeros_like(theta)
        for l in reversed(range(layers)):
            phase,first,last,beta=history[l]
            grad[l,1]=2*np.vdot(adj,-1j*sum(pauli(last,'X',(q,),n) for q in range(n))).real
            adj=evolve(adj,mixers,np.array([beta]),n,inverse=True)
            grad[l,0]=2*np.vdot(adj,-1j*scaled*first).real
            adj=adj*phase.conj()
        m=.9*m+.1*grad;v=.999*v+.001*grad**2
        theta-=.1*(m/(1-.9**(t+1)))/(np.sqrt(v/(1-.999**(t+1)))+1e-8)
    return probs,float(best)

def candidates(graph,start,attached,budget,cost):
    """Generate short alternatives plus one guaranteed shortest connector.
    Length cap applies to unique physical directed edge bits.
    """
    full=graph.copy()
    # Connected nodes terminate a packet; no path traverses them internally.
    for node in attached:full.remove_edges_from(list(full.out_edges(node)))
    sentinel=-1
    full.add_edges_from(((v,sentinel,{'weight':0.}) for v in sorted(attached)))
    options=[];used=set()
    for path in islice(nx.shortest_simple_paths(full,start,sentinel,weight='weight'),96):
        path=path[:-1];ed=list(zip(path,path[1:]))
        if not options and len(ed)>budget:
            raise ValueError('Shortest connector exceeds qubit budget; increase --qubits')
        if len(ed)>budget or len(used|set(ed))>budget:continue
        if ed not in options:
            options.append(ed);used.update(ed)
        if len(used)==budget or len(options)>=4:break
        # A finite DAG bounds path count. Limit enumeration separately in large local graphs.
        if len(options)==1 and len(used)>=budget-1:break
    return sorted(used),options

def routes(method,parts,anchors,backbone_links,adj,cost,caps,bs,a,cache):
    selected=list(backbone_links);detail=[];rng=np.random.default_rng(a.seed+17)
    for c,part in enumerate(parts):
        root=anchors[c];G=nx.DiGraph();G.add_nodes_from(part)
        for u in part:
            for v in part:
                if adj[u,v] and cost[u,v]<=caps[u]:G.add_edge(u,v,weight=float(cost[u,v]))
        dist=nx.single_source_dijkstra_path_length(G.reverse(copy=False),root,weight='weight')
        if len(dist)!=len(part):raise ValueError('An intra-cluster node cannot reach its gateway')
        G.remove_edges_from([(u,v) for u,v in G.edges if (dist[u],u)<=(dist[v],v)])
        attached={root}
        while len(attached)<len(part):
            far=max(set(part)-attached,key=lambda v:(dist[v],v))
            path=min((p for node,p in nx.single_source_dijkstra_path(G,far,weight='weight').items()
                      if node in attached),key=lambda p:sum(cost[i,j] for i,j in zip(p,p[1:])))
            # Attach an intermediate segment first if this packet needs too many hops.
            start=path[max(0,len(path)-1-max(1,a.qubits//2))]
            edges,options=candidates(G,start,attached,a.qubits,cost)
            bits,diag,valid=local_objective(edges,start,attached,cost)
            idx=np.flatnonzero(valid);n=len(edges); seed=int(rng.integers(2**30))
            repair=False;mass=None;observed=None
            if len(idx)==1: pick=idx[0]
            elif method=='greedy':
                # Pick the first hop with greatest remaining geometric progress to the gateway.
                route=min(options,key=lambda es:(dist[es[0][1]],len(es),es))
                pick=next(i for i in idx if set(e for e,p in zip(edges,bits[i]) if p)==set(route))
            elif method=='local_oracle':pick=idx[np.argmin(diag[idx])]
            else:
                if method=='qaoa':
                    probs,_=qaoa_distribution(diag,n,a.qaoa_layers,seed,a.iterations)
                else:
                    gates=cache[n][0];model=Profile('ideal',n)
                    h=(diag-diag.min())/max(np.ptp(diag),1e-12)
                    theta,_=train(gates,h,model,0,seed,a.iterations)
                    probs=np.abs(evolve(zero(n),gates,theta,n)[0])**2
                probs=np.clip(probs,0,None);probs/=probs.sum()
                samples=rng.choice(len(diag),p=probs,size=a.shots)
                mass=float(probs[valid].sum());observed=int(valid[samples].sum())
                feasible=samples[valid[samples]]
                if len(feasible):pick=feasible[np.argmin(diag[feasible])]
                else:
                    # Same deterministic repair criterion for both quantum methods.
                    repair=True
                    best_sample=samples[np.argmin(diag[samples])]
                    hamming=np.abs(bits[idx]-bits[best_sample]).sum(1)
                    pick=idx[np.lexsort((diag[idx],hamming))[0]]
            chosen=[e for e,b in zip(edges,bits[pick]) if b]
            selected.extend(chosen);attached.update(v for e in chosen for v in e)
            detail.append(dict(cluster=c,source=int(start),seed=seed,edge_bits=n,feasible_assignments=len(idx),
                    optimal_local_cost=float(diag[idx].min()),selected_cost=float(diag[pick]),feasible_mass=mass,
                    feasible_shots=observed,repaired=repair,edges=edges,selected=chosen))
    graph=nx.DiGraph();graph.add_nodes_from(range(len(adj)));graph.add_edges_from(selected)
    spent=np.zeros(len(adj))
    for u,v in graph.edges:spent[u]+=cost[u,v]
    valid=(all(nx.has_path(graph,i,bs) for i in graph) and np.all(spent<=caps+1e-8)
           and graph.out_degree(bs)==0 and all(graph.out_degree(v)==1 for v in graph if v!=bs)
           and all(adj[u,v] for u,v in graph.edges))
    if not valid:raise ValueError('Final radius, energy, degree or reachability check failed')
    return dict(total_energy=float(spent.sum()),links=list(graph.edges),energy_per_node=spent.tolist(),
                repaired=sum(x['repaired'] for x in detail),nontrivial=sum(x['feasible_assignments']>1 for x in detail),
                all_nodes_reach_bs=True,subproblems=detail)

def run_wsn(a,opts):
    if not 1<=a.qubits<=14 or a.shots<1 or a.epsilon<=0 or a.qaoa_layers<1:raise ValueError('Invalid simulation settings')
    xy,roles,adj,cost,caps=network(a.network,a.seed,a.epsilon)
    parts=partitions(adj,a.clusters,a.seed);bs=roles.index('BS')
    anchors,back=backbone(parts,adj,cost,caps,bs)
    # Discover the ansatz once per subproblem width, using only the expressibility/PST objective.
    class Lazy(dict):
        def __missing__(self,n):
            cfg=settings(a.preset,n)
            for k,v in opts.items():
                if not hasattr(cfg,k):raise ValueError(k)
                setattr(cfg,k,v)
            val=search(n,Profile('ideal',n),cfg,'qbsa','wsn',a.seed+109*n)
            self[n]=val
            return val
    cache=Lazy()
    results={k:routes(k,parts,anchors,back,adj,cost,caps,bs,a,cache)
             for k in ['qbsa','qaoa','greedy','local_oracle']}
    summary={k:{s:r[s] for s in ['total_energy','repaired','nontrivial','all_nodes_reach_bs']} for k,r in results.items()}
    for k in ['qaoa','greedy']:
        summary[k]['qbsa_saving_pct']=100*(1-results['qbsa']['total_energy']/results[k]['total_energy'])
    record=dict(seed=a.seed,network=str(a.network),radius=25,epsilon=a.epsilon,qubit_cap=a.qubits,shots=a.shots,
                iterations=a.iterations,qaoa_layers=a.qaoa_layers,preset=a.preset,nodes=len(xy),directed_links=int(adj.sum()),
                parts=parts,anchors=anchors,backbone=back,roles=roles,xy=xy.tolist(),summary=summary,results=results,
                searches={n:v[1] for n,v in cache.items()})
    # Full Eq. 23 instances are available separately; they can be submitted to a classical BQM solver.
    # Edge and slack budgets here are independent of the bounded quantum subproblems above.
    full=[]
    for c,vs in enumerate(parts):
        edges=[(i,j) for i in vs for j in vs if adj[i,j]]
        supply={v:(1 if v!=anchors[c] else 1-len(vs)) for v in vs}
        full.append(sparse_qubo(edges,cost,caps,supply))
    dump(a.out/'full_cluster_qubos.json',full)
    dump(a.out/'wsn.json',record)
    return record
