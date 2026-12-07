import json
from pathlib import Path
import numpy as np
from .circuit import mask
DATA=Path(__file__).resolve().parents[1]/'data'

class Profile:
    def __init__(self,name,n):
        self.name,self.n=name,n
        self.data={} if name=='ideal' else json.loads((DATA/'profiles.json').read_text())[name]
        if self.data and n>len(self.data['physical']): raise ValueError('Snapshot path too short')
        self.edges=([(i,i+1) for i in range(n-1)] if not self.data else
                    [tuple(map(int,k.split(','))) for k in self.data['cz'] if max(map(int,k.split(',')))<n])
        self.readout=np.array(self.data.get('readout',[[0,0]]*n)[:n])
        self.zero_weights=np.ones(2**n)
        for q,(p10,p01) in enumerate(self.readout):
            self.zero_weights*=np.where(mask(n,q),p01,1-p10)

    def gate_error(self,g):
        if not self.data: return 0.
        if len(g.wires)==2: return self.data['cz'][','.join(map(str,sorted(g.wires)))]
        rates=self.data['singles'][g.wires[0]]
        # Rz is virtual. Model a generic Rx with two SX pulses if no RX calibration exists.
        if g.name=='RX': return rates.get('rx',1-(1-rates['sx'])**2)
        if g.name=='X': return rates['x']
        if g.name in ('RZ','S','SDG','I'): return rates.get('rz',0.)
        return rates['sx']
