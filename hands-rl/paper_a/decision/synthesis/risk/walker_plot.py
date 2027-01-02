import matplotlib.pyplot as plt,numpy as np,csv
from pathlib import Path
d=Path('walker')
s=list(csv.DictReader((d/'tests.csv').open()))
fig,ax=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
for k,ep in enumerate(['mean','tail']):
    a=ax[k]
    for j,(name,title) in enumerate([('greedy','Greedy'),('grid','Full grid'),('never','Never buy')]):
        x,l,u=np.array([[float(r[h]) for h in ['difference','lower','upper']] for r in s if r['endpoint']==ep and r['reference']==name]).T
        a.errorbar(x,np.arange(4)[::-1]+.2*(1-j),xerr=[x-l,u-x],fmt='os^'[j],ms=4,capsize=2,color=['#00786f','#b64d13','#5258b3'][j],label=title)
    a.axvline(0,ls='--',color='#133949',lw=.95)
    a.set_yticks([3,2,1,0],['Now · clean','Now · shock','Lag · clean','Lag · shock'] if k==0 else ['']*4)
    a.set_title('Mean net return' if k==0 else 'Worst-decile return',weight='bold')
    a.grid(axis='x',alpha=.22)
    a.set_xlabel('Adjusted recursion minus reference')
fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=9)
fig.savefig('../walker_stop.png',dpi=185,bbox_inches='tight')
