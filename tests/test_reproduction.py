import unittest
import json
import numpy as np
import torch
import networkx as nx
from scipy.stats import beta
from qbsa.circuit import Gate,apply,evolve,zero,instantiate,depth,simplify,draw_errors,nparams
from qbsa.noise import Profile,DATA
from qbsa.search import Encoder,Settings,qfeatures,haar_kl,search,metrics
from qbsa.vqe import energy_grad,exact_density,molecular,fixed,score
from qbsa.routing import network,sparse_qubo,local_objective,qaoa_distribution

def close(a,b,atol=1e-9):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1e-8)
class ReproductionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.rng=np.random.default_rng(19)
    def test_big_endian_bell_and_inverse(self):
        g=[Gate('H',(0,)),Gate('CX',(0,1))]
        state=evolve(zero(2),g,np.array([]),2)
        close(state[0],[2**-.5,0,0,2**-.5]);close(evolve(state,g,np.array([]),2,inverse=True),zero(2))
    def test_against_pennylane(self):
        import pennylane as qml
        g=instantiate([('RX',(0,)),('RY',(1,)),('RZ',(0,)),('CZ',(0,1)),('H',(2,)),('RZZ',(1,2)),('CX',(2,0))])
        th=np.arange(nparams(g))*.31+.75
        @qml.qnode(qml.device('default.qubit',wires=3))
        def ref():
            for a in g:
                if a.name in ['RX','RY','RZ']:getattr(qml,a.name)(a.at(th),a.wires)
                elif a.name=='RZZ':qml.IsingZZ(a.at(th),a.wires)
                else:{'CX':qml.CNOT,'CZ':qml.CZ,'H':qml.Hadamard}[a.name](a.wires)
            return qml.state()
        close(evolve(zero(3),g,th,3)[0],ref())
    def test_compression_arbitrary_input(self):
        choices=[('H',(0,)),('H',(1,)),('RZ',(0,)),('RX',(1,)),('RZZ',(0,1)),
                 ('CZ',(0,1)),('CX',(0,1)),('X',(1,)),('S',(0,)),('SDG',(0,))]
        for _ in range(14):
            g=instantiate([choices[i] for i in self.rng.integers(len(choices),size=30)])
            th=self.rng.normal(size=nparams(g));v=np.eye(4,dtype=complex)
            ref=evolve(v,g,th,2)
            for mode in [False,True]:
                compact=simplify(g,th,mode)
                out=evolve(v,compact,np.array([]),2)
                overlap=np.vdot(ref,out)/4
                close(out,ref*overlap);close(abs(overlap),1)
                self.assertLessEqual(len(compact),len(g))
    def test_commuting_gate_fusion_and_depth(self):
        g=[Gate('RZ',(0,),angle=.3),Gate('CZ',(0,1)),Gate('RZ',(0,),angle=-.3)]
        self.assertEqual([a.name for a in simplify(g,np.array([]))],['CZ'])
        self.assertEqual(depth([Gate('H',(0,)),Gate('X',(1,)),Gate('CZ',(0,1))],2),2)
    def test_fixed_qaoa_first_layer(self):
        terms={'ZZI':.4,'ZIZ':-.7,'IIZ':.14,'XXX':-.5}
        for mode in ('full','diagonal'):
            q,_=fixed('qaoa',2,3,[(0,1),(1,2)],terms,mode)
            rt,b=fixed('rtqaoa',2,3,[(0,1),(1,2)],terms,mode)
            th=self.rng.uniform(0,b)
            close(evolve(zero(3),q,th,3),evolve(zero(3),rt,th,3))
    def test_haar_mass_and_tail(self):
        vals=self.rng.beta(1,15,size=90000)
        self.assertLess(haar_kl(vals,4,12),.003)
        for n in (2,8,14):self.assertTrue(np.isfinite(haar_kl([1,.999,.01],n,75)))
    def test_echo(self):
        cfg=Settings(pairs=20,bins=8,pst_shots=4000,noise_paths=4)
        g=instantiate([('H',(0,)),('RX',(1,)),('CZ',(0,1))])
        self.assertEqual(metrics(g,Profile('ideal',2),cfg,self.rng)[1],1)
        noisy=Profile('fez',2);_,pst,_=metrics(g,noisy,cfg,self.rng)
        self.assertTrue(.8<pst<1)
    def test_quantum_feature_finite_difference(self):
        x=torch.randn(3,2,dtype=torch.double,requires_grad=True)
        for pos in (False,True):
            w=torch.randn((2,2,2) if pos else (2,2),dtype=torch.double,requires_grad=True)
            for order in ('figure','equation'):
                self.assertTrue(torch.autograd.gradcheck(lambda x,w:qfeatures(x,w,pos,order),(x,w),atol=1e-5))
    def test_last_z_unobservable_in_figure(self):
        x=torch.tensor([[.3,.7]],dtype=torch.float64)
        w=torch.ones((2,2,2),requires_grad=True,dtype=torch.float64)
        g=torch.autograd.grad(qfeatures(x,w,True,'figure').sum(),w)[0]
        close(g[-1,1].numpy(),0)
    def test_architecture_shape_and_gradients(self):
        model=Encoder(Settings(slots=9,width=2),7,'qbsa')
        y=model();self.assertEqual(tuple(y.shape),(9,7))
        (y*torch.randn_like(y)).sum().backward()
        for p in [model.p,model.q,model.feature,model.phase,model.feed]:
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().max()>1e-7)
    def test_score_gradient_sign(self):
        # For a 2-operation slot, averaging Eq. 19 over all categorical choices
        # yields the gradient of expected cost when the sampling law is detached.
        logits=torch.tensor([.2,-.2],requires_grad=True)
        p=logits.softmax(0);c=torch.tensor([.2,1.])
        g=torch.autograd.grad((p.detach()*c*logits.log_softmax(0)).sum(),logits,retain_graph=True)[0]
        close(g,torch.autograd.grad((p*c).sum(),logits)[0],1e-7);self.assertLess(g[0].item(),0)
    def test_vqe_adjoint(self):
        g=instantiate([('RX',(0,)),('RY',(1,)),('CZ',(0,1)),('RZ',(1,)),('RX',(0,))])
        th=self.rng.normal(size=nparams(g));model=Profile('fez',2)
        h=np.array([.1,2.,-1.5,.85]);err=draw_errors(g,model,12,self.rng)
        calc=lambda x:energy_grad(g,x,2,0,h,err,12)
        e,grad=calc(th)
        for i in range(len(th)):
            dx=np.eye(len(th))[i]*1e-5
            close(grad[i],(calc(th+dx)[0]-calc(th-dx)[0])/2e-5,1e-8)
    def test_exact_channel_and_trajectory(self):
        g=instantiate([('H',(0,)),('RX',(1,)),('CZ',(0,1)),('RY',(0,))])
        model=Profile('fez',2);th=np.array([.37,.51])
        rho=exact_density(g,th,model,0);close(rho,rho.conj().T);close(rho.trace(),1)
        self.assertGreater(np.linalg.eigvalsh(rho).min(),-1e-12)
        n=40000;v=evolve(zero(2,n),g,th,2,draw_errors(g,model,n,self.rng))
        close(v.T@v.conj()/n,rho,.0025)
    def test_molecular_reference(self):
        for m in ['H2','LiH','BeH2']:
            mol,H=molecular(m,'ideal');n=mol['n']
            idx=[i for i in range(2**n) if all(format(i,f'0{n}b')[s::2].count('1')==mol['electrons']//2 for s in [0,1])]
            close(np.linalg.eigvalsh(H.toarray()[np.ix_(idx,idx)])[0],mol['fci'])
            hf=(2**mol['electrons']-1)<<(n-mol['electrons'])
            close(H[hf,hf].real,mol['scf'])
    def test_real_calibrations(self):
        for name in ['fez','kingston','marrakesh','pittsburgh','torino']:
            d=Profile(name,8)
            self.assertEqual(len(d.readout),8);self.assertTrue(nx.is_connected(nx.Graph(d.edges)))
            self.assertTrue(0<d.gate_error(Gate('CZ',d.edges[0]))<.15)
    def test_wsn_graph(self):
        xy,role,adj,c,cap=network('figure',42,.1)
        self.assertEqual((len(xy),role.count('CH'),adj.sum()),(109,8,1750))
        self.assertTrue(np.array_equal(adj,adj.T));self.assertTrue(nx.is_connected(nx.from_numpy_array(adj)))
    def test_full_qubo_capacity_and_flow(self):
        edges=[(0,1),(0,2),(1,2)];cost=np.array([[0,1,5],[0,0,1],[0,0,0]])
        q=sparse_qubo(edges,cost,np.array([2,1,np.inf]),{0:1,1:0,2:-1},1)
        bits=np.array([list(map(int,format(i,f"0{q['n_qubits']}b"))) for i in range(2**q['n_qubits'])])
        energy=np.full(len(bits),q['offset'])
        for i,j,x in q['upper_triangular']:energy+=x*bits[:,i]*bits[:,j]
        close(energy.min(),2);close(bits[energy.argmin(),:3],[1,0,1])
    def test_local_qubo_and_quantum_distribution(self):
        cost=np.array([[0.,1.,6.],[0,0,2.],[0,0,0]])
        bits,diag,ok=local_objective([(0,1),(0,2),(1,2)],0,{2},cost)
        self.assertEqual(ok.sum(),2);self.assertEqual(diag[ok].min(),3)
        probs,_=qaoa_distribution(diag,3,2,12,12);close(probs.sum(),1)
    def test_seeded_end_to_end(self):
        s=Settings(steps=2,slots=6,batch=2,pairs=8,bins=4,width=2,finalists=1)
        a=search(2,Profile('ideal',2),s,'qbsa','vqe',18)
        b=search(2,Profile('ideal',2),s,'qbsa','vqe',18)
        self.assertEqual(a,b)
if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
