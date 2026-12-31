from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
rows=list(csv.DictReader(Path('phase/cells.csv').open()))
a=np.array([[float(r['mean']),float(r['tail'])] for r in rows]).reshape(9,2,2,3,3,2)
x=(a[...,1,:]-a[...,0,:]).mean(2)
labels=[r['task'].capitalize()+' '+r['algorithm'].upper() for r in rows[::36]]
fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for i,ax in enumerate(axes):
    for j,c in enumerate(['#126965','#b24d29']):
        y=np.arange(9)+.29*(j-.5)
        v=x[:,1,:,j]
        ax.scatter(v,np.repeat(y[:,None],3,axis=1),s=12,color=c,alpha=.45)
        ax.scatter(v.mean(-1),y,s=28,color=c,marker='D',label=['Mean','Lower decile'][j])
    ax.axvline(0,color='#20353a',lw=.7)
    ax.set_yticks(range(9),labels)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title(['Mean return','Worst-decile return'][i])
    ax.set_xlabel('Selected minus original')
    ax.tick_params(labelsize=9)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig('../phase.png',dpi=180)
