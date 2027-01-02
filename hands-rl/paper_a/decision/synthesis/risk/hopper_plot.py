from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,csv
rows=list(csv.DictReader(Path('hopper/tests.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(9.5,3.7),layout='constrained')
for a,name in zip(axes,['mean','tail']):
    for j,(ref,title) in enumerate([('fixed','Tuned four'),('velocity','Velocity score'),('static','Static score'),('flexible','Flexible count')]):
        data=[r for r in rows if r['reference']==ref and r['endpoint']==name]
        v,l,u=np.array([[float(r[k]) for r in data] for k in ['difference','lower','upper']])
        a.errorbar(v,np.arange(4)[::-1]+.17*(1.5-j),xerr=[v-l,u-v],color=['#00786f','#b24c0a','#4d52ab','#982776'][j],marker='o^sD'[j],ls='none',capsize=2,ms=4,lw=1.4,label=title)
    a.axvline(0,lw=1,ls='--',color='#16354b')
    a.set_yticks([3,2,1,0],['Now · 0','Now · .20','Lag · 0','Lag · .20'] if a==axes[0] else ['']*4)
    a.grid(axis='x',alpha=.2)
    a.set_title('Mean net return' if name=='mean' else 'Worst-decile net return',weight='bold')
    a.set_xlabel('Action score minus reference')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=9)
fig.savefig('../hopper_budget.png',bbox_inches='tight',dpi=190)
