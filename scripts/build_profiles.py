"""Export a small connected path from each public Qiskit snapshot. Run at project root."""
import json, hashlib
from pathlib import Path
from importlib.metadata import distribution, version

def make(src):
    data=json.loads(src.read_text())
    gates={}
    for gate in data['gates']:
        e=next((p['value'] for p in gate['parameters'] if p['name']=='gate_error'),None)
        if e is not None: gates[gate['gate'],tuple(gate['qubits'])]=e
    valid=[q for (k,q),e in gates.items() if k=='cz' and 0<=e<.15]
    neighbors={}
    for a,b in valid:
        neighbors.setdefault(a,set()).add(b)
        neighbors.setdefault(b,set()).add(a)
    def path(seq):
        if len(seq)==8: return seq
        for b in sorted(neighbors[seq[-1]]-set(seq)):
            found=path(seq+[b])
            if found: return found
    wires=next(x for q in sorted(neighbors) if (x:=path([q])))
    singles=[{k:gates[k,(q,)] for k in ('rz','x','sx','rx') if (k,(q,)) in gates} for q in wires]
    readout=[]
    for q in wires:
        p={x['name']:x['value'] for x in data['qubits'][q]}
        readout.append([p['prob_meas1_prep0'],p['prob_meas0_prep1']])
    edges={f'{i},{j}':gates.get(('cz',(a,b)),gates.get(('cz',(b,a)))) for i,a in enumerate(wires)
           for j,b in enumerate(wires) if i<j and ((a,b) in valid or (b,a) in valid)}
    return dict(device=data['backend_name'],snapshot=data['last_update_date'],file_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                provider_version=version('qiskit-ibm-runtime'),physical=wires,singles=singles,readout=readout,cz=edges)

if __name__=='__main__':
    base=Path(distribution('qiskit-ibm-runtime').locate_file('qiskit_ibm_runtime/fake_provider/backends'))
    profiles={name:make(base/name/f'props_{name}.json') for name in ['fez','kingston','marrakesh','pittsburgh','torino']}
    Path('data/profiles.json').write_text(json.dumps(profiles,indent=2))
