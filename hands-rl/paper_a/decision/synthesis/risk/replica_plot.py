from pathlib import Path
import numpy as np,csv
import matplotlib.pyplot as plt
q=Path('replica')
rows=[r for r in csv.DictReader((q/'cells.csv').open()) if r['method']=='H30']
fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
for ax,k in zip(axes,('mean','tail')):
    a=np.array([[float(next(r[k] for r in rows if r['variant']==v and int(r['motor'])==m)) for v in ('plain','weighted')] for m in range(38110,38122)])
    ax.axvline(0,lw=.9,color='#193149')
    for j,x in enumerate(a):
        ax.plot(x,[j,j],color='#9eaeba',lw=1.3)
    for i,c in enumerate(('#167366','#c65c25')):
        ax.scatter(a[:,i],range(len(a)),marker=['o','x'][i],s=27,color=c,zorder=3,label=['Plain','Weighted'][i])
    ax.set_yticks(range(12),np.arange(38110,38122))
    ax.set_title('Mean' if k=='mean' else 'Lower decile')
    ax.set_xlabel('J30 minus H30')
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.tight_layout(rect=(0,.08,1,1))
fig.savefig('../replica.png',dpi=180)
