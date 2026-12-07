"""Values read directly from the supplied arXiv v1 figures. Never imported by the search."""
import csv
from pathlib import Path

def write(name,fields,rows):
    folder=Path('reference');folder.mkdir(exist_ok=True)
    with (folder/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)

def main():
    methods={'random':[.29],'qaoa':[.42,.72,.60,.45,.32],'rtqaoa':[.01,.24,.37,.73,.40],
             'hea':[.40,.65,.34,.49,.47],'dqas':[.89],'sa':[.92],'qbsa':[.95]}
    write('fig5.csv',['method','layers','paper_accuracy'],[(m,i,x) for m,vs in methods.items() for i,x in enumerate(vs,1)])
    molecules=['H2','LiH','BeH2']
    conditions=['ideal_to_ideal','ideal_to_noisy','noisy_to_noisy']
    write('fig6.csv',['condition','molecule','paper_accuracy'],[(c,m,a) for c,vs in zip(conditions,[[.95,.94,.85],[.90,.67,.51],[.94,.71,.54]]) for m,a in zip(molecules,vs)])
    devices=['fez','kingston','marrakesh','pittsburgh','torino']
    values=[[.94,.71,.54],[.99,.69,.56],[.97,.65,.60],[.87,.74,.61],[.95,.68,.54]]
    write('fig7.csv',['device','molecule','paper_accuracy'],[(d,m,a) for d,vs in zip(devices,values) for m,a in zip(molecules,vs)])
    table=[[98.94,98.59,100,56.10,67,84.85,53.88,66.84,86.31],
           [100,97.10,100,57,67,82.50,57.04,66.84,87.64],
           [100,89.23,98.33,55.10,67,89.50,53.79,62.05,85.92],
           [101.15,98.45,98.36,64,63.92,84.85,69.66,55.37,86.31],
           [104.21,88.24,98.15,59.30,67,82.50,58.55,68.42,86.31]]
    write('table1.csv',['device','molecule','accuracy_ratio_pct','gate_ratio_pct','depth_ratio_pct'],
          [(d,m,*v[i::3]) for d,v in zip(devices,table) for i,m in enumerate(molecules)])
    write('fig9.csv',['method','paper_energy'],[('qbsa',2771.01),('qaoa',3030.07),('greedy',4671.78)])
if __name__=='__main__':main()
