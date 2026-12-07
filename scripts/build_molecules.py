"""Recompute active-space Jordan-Wigner Pauli lists and independent spin-sector CASCI energies."""
import json
from pathlib import Path
import numpy as np
import pennylane as qml
from pyscf import gto,scf,mcscf,ao2mo,lib

SYSTEMS={'H2':('H 0 0 0; H 0 0 .74',2,2),
         'LiH':('Li 0 0 0; H 0 0 1.60',3,2),
         'BeH2':('H 0 0 -1.326; Be 0 0 0; H 0 0 1.326',4,4)}

def build(atom,orbitals,electrons):
    mol=gto.M(atom=atom,basis='sto-3g',unit='Angstrom',verbose=0)
    mf=scf.RHF(mol).run(conv_tol=1e-12)
    cas=mcscf.CASCI(mf,orbitals,electrons)
    exact=cas.kernel()[0]
    h1,core=cas.get_h1eff()
    eri=ao2mo.restore(1,cas.get_h2eff(),orbitals)
    # (p s | q r) multiplies a†p a†q ar as.
    fermion=qml.qchem.fermionic_observable(np.array([core]),h1,eri.transpose(0,2,3,1))
    words=qml.jordan_wigner(fermion,ps=True,tol=1e-11)
    words.simplify(tol=1e-10)
    n=2*orbitals
    terms={''.join(p.get(i,'I') for i in range(n)):float(np.real(c)) for p,c in words.items()}
    mat=words.to_mat(wire_order=list(range(n)))
    ids=[i for i in range(2**n) if all(format(i,f'0{n}b')[s::2].count('1')==electrons//2 for s in (0,1))]
    sector=float(np.linalg.eigvalsh(mat[np.ix_(ids,ids)])[0])
    if abs(sector-exact)>1e-8: raise ValueError((sector,exact))
    return dict(geometry_angstrom=atom,basis='STO-3G',mapping='Jordan-Wigner',n=n,electrons=electrons,
                frozen_core_orbitals=cas.ncore,active_spatial_orbitals=orbitals,scf=float(mf.e_tot),
                fci=float(exact),sector_eigenvalue=sector,terms=terms)

if __name__=='__main__':
    lib.num_threads(1)
    for name,spec in SYSTEMS.items():
        d=build(*spec)
        print(name,d['scf'],d['fci'],len(d['terms']))
        Path(f'data/{name}.json').write_text(json.dumps(d,indent=2))
