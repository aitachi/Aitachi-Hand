from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
q=Path('allocation')
rows=list(csv.DictReader((q/'pairs.csv').open()))
tests=list(csv.DictReader((q/'tests.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(9.4,3.9),gridspec_kw={'width_ratios':[1.35,1]})
labels=[r['task'].title()+' '+r['algorithm'].upper() for r in tests[::2]]
for j,color in enumerate(['#146b61','#b74624']):
    delta=np.array([float(r['estimate']) for r in tests[j::2]])
    axes[0].barh(np.arange(9)+.36*(j-.5),delta,.34,color=color,label=['Mean','Worst decile'][j])
axes[0].set_yticks(range(9),labels)
axes[0].invert_yaxis()
axes[0].tick_params(axis='both',labelsize=8)
axes[0].axvline(0,color='#183a48',lw=.7)
axes[0].set_title('EVSI minus uniform allocation',fontsize=11)
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,-.26),ncol=2,frameon=False,fontsize=8)
axes[0].ticklabel_format(style='sci',axis='x',scilimits=(0,0))
n=np.array([int(r['n']) for r in rows if r['method']=='evsi'])
counts=np.array([sum(n==i) for i in range(20,61,10)])
assert len(n)==1140 and n.mean()==40
axes[1].bar(range(5),counts,color=['#35697b','#528395','#aebdc5','#4c9786','#146b61'])
axes[1].set_xticks(range(5),range(20,61,10))
axes[1].set_title('EVSI allocations across blocks',fontsize=11)
axes[1].set_xlabel('Calibration pairs per exchange',fontsize=9)
axes[1].set_ylim(0,counts.max()*1.15)
for j,v in enumerate(counts):axes[1].text(j,v+6,str(v),ha='center',fontsize=9)
for ax in axes:ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig('../allocation.png',dpi=180)
print(counts)
