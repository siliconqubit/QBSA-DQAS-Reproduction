"""Generate figures only from saved records; overlay transcribed reference points."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import PercentFormatter
from .bench import csvout,DEVICES,MOLECULES

REF=Path(__file__).resolve().parents[1]/'reference'
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def accuracy_panel(ax,labels,measured,target):
    x=np.arange(len(labels));v=np.array([float(r['accuracy']) for r in measured])
    lo=[float(r['ci95_lo']) for r in measured];hi=[float(r['ci95_hi']) for r in measured]
    ax.errorbar(x-.10,v,yerr=np.maximum(0,[v-lo,hi-v]),fmt='o',ms=5,capsize=3,color='#11666e',label='Independent run (95% Wilson CI)')
    ax.scatter(x+.10,target,marker='D',s=26,color='#b65a32',label='Paper')
    ax.set(xticks=x,xticklabels=labels,ylim=(-.04,1.06),ylabel='Fraction meeting energy threshold')
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.2)
def save(fig,folder,name):
    fig.tight_layout();fig.savefig(folder/name,dpi=160,bbox_inches='tight');plt.close(fig)
def figures(folder):
    folder=Path(folder)
    if (folder/'wsn.json').exists():plot_wsn(folder)
    if not (folder/'summary.csv').exists():return
    summary=rows(folder/'summary.csv')
    index={(r['molecule'],r['method'],int(r['layers']),r['search_device'],r['eval_device']):r for r in summary}
    comparisons=[]
    def compare(fig,ref,r):
        comparisons.append(dict(target=fig,molecule=r['molecule'],method=r['method'],layers=r['layers'],search_device=r['search_device'],
                eval_device=r['eval_device'],paper_accuracy=ref,measured_accuracy=r['accuracy'],
                difference_pp=round(100*(float(r['accuracy'])-float(ref)),4),n=r['n'],ci95_lo=r['ci95_lo'],ci95_hi=r['ci95_hi']))
    r5=rows(REF/'fig5.csv')
    keys=[('H2',x['method'],int(x['layers']),'ideal','ideal') for x in r5]
    if all(k in index for k in keys):
        fig,ax=plt.subplots(figsize=(11.5,4.1))
        labels=[x['method'].upper()+(f" {x['layers']}" if x['method'] in ('hea','qaoa','rtqaoa') else '') for x in r5]
        accuracy_panel(ax,labels,[index[k] for k in keys],[float(r['paper_accuracy']) for r in r5])
        ax.tick_params(axis='x',rotation=48);ax.legend(fontsize=8);ax.set_title('H₂ in the ideal simulator · Figure 5')
        save(fig,folder,'fig5.png')
        for x,k in zip(r5,keys):compare('fig5',x['paper_accuracy'],index[k])
    for fig_no,conditions,key in [(6,['ideal_to_ideal','ideal_to_noisy','noisy_to_noisy'],'condition'),(7,DEVICES,'device')]:
        ref={(r['molecule'],r[key]):float(r['paper_accuracy']) for r in rows(REF/f'fig{fig_no}.csv')}
        if not all((m,'qbsa',1,'fez','fez') in index for m in MOLECULES):continue
        fig,axs=plt.subplots(1,3,figsize=(12,3.9),sharey=True)
        for m,ax in zip(MOLECULES,axs):
            measured=[];target=[]
            for cond in conditions:
                sm,em=({'ideal_to_ideal':('ideal','ideal'),'ideal_to_noisy':('ideal','fez-frozen'),
                        'noisy_to_noisy':('fez','fez')}[cond] if fig_no==6 else (cond,cond))
                r=index[m,'qbsa',1,sm,em];measured.append(r);target.append(ref[m,cond]);compare(f'fig{fig_no}',ref[m,cond],r)
            labs=['ideal / ideal','ideal / Fez¹','Fez / Fez'] if fig_no==6 else [d.title() for d in conditions]
            accuracy_panel(ax,labs,measured,target);ax.set_title(m);ax.tick_params(axis='x',rotation=32)
            if ax!=axs[0]:ax.set_ylabel('')
        axs[0].legend(fontsize=7,loc='lower left')
        fig.suptitle('Search / evaluation · ¹frozen ideal-trained parameters' if fig_no==6 else 'Calibrated local-noise reconstruction · Figure 7')
        save(fig,folder,f'fig{fig_no}.png')
    table=[]
    for r in rows(REF/'table1.csv'):
        k=(r['molecule'],'qbsa',1,r['device'],r['device'])
        if k not in index:continue
        row={'molecule':k[0],'device':k[3]}
        for metric in ('accuracy_ratio_pct','gate_ratio_pct','depth_ratio_pct'):
            row['paper_'+metric]=r[metric];row['measured_'+metric]=index[k][metric]
        table.append(row)
    csvout(folder/'table1_comparison.csv',table)
    csvout(folder/'accuracy_comparison.csv',comparisons)

def plot_wsn(folder):
    r=json.loads((folder/'wsn.json').read_text());xy=np.array(r['xy']);roles=np.array(r['roles'])
    fig,axs=plt.subplots(2,2,figsize=(12,6.8),sharex=True,sharey=True)
    for method,ax in zip(['initial','qbsa','qaoa','greedy'],axs.ravel()):
        if method=='initial':
            edges=np.argwhere(np.triu(((xy[:,None]-xy)**2).sum(2)<=r['radius']**2,1))
            title=f"Radius graph · {r['nodes']} nodes"
        else:
            data=r['results'][method];edges=np.array(data['links']);title=f"{method.upper()} · cost {data['total_energy']:.2f}"
        ax.add_collection(LineCollection(xy[edges],colors='#69869a',alpha=.2 if method=='initial' else .78,linewidths=.6 if method=='initial' else 1.2))
        for role,c,s,m in [('sensor','#405b6d',10,'o'),('CH','#208e78',28,'o'),('BS','#d16829',40,'s')]:
            ax.scatter(*xy[roles==role].T,s=s,c=c,marker=m,label=role,zorder=3)
        ax.set_aspect('equal');ax.set_title(title,loc='left',size=11);ax.set_xlabel('x (network units)')
    axs[0,0].legend(ncol=3,fontsize=7,loc='lower left')
    fig.suptitle('Routing on reconstructed node positions · Figure 9')
    save(fig,folder,'fig9.png')
