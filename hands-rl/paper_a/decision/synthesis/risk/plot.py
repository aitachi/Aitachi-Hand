import numpy as np,csv
from pathlib import Path
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','font.size':9})
def table(f):return list(csv.DictReader(Path(f).open()))
def make():
    rows=table('contrasts.csv')
    fig,ax=plt.subplots(1,2,figsize=(9.5,3.6),sharey=True)
    for i,ref in enumerate(['mean','rule']):
        select=[r for r in rows if r['reference']==ref]
        keys=[r['task'].title()+' · '+r['algorithm'].upper() for r in select[::2]]
        a=np.array([float(r['difference']) for r in select]).reshape(-1,2)
        for j,c in enumerate(['#126965','#b24d29']):
            ax[i].barh(np.arange(9)+.35*(j-.5),a[:,j],height=.34,color=c,label=['Mean','Lower decile'][j])
        ax[i].set_yticks(np.arange(9),keys)
        ax[i].axvline(0,color='#20353a',lw=.6)
        ax[i].set_title('Risk minus '+['mean threshold','selected rule'][i])
        ax[i].set_xlabel('Paired change in net return')
    ax[0].invert_yaxis()
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.11,1,1))
    fig.savefig('../locomotion.png',dpi=180)
    plt.close(fig)
def price():
    rows=table('pricing/tests.csv')
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.4))
    for i,task in enumerate(['pendulum','cart']):
        q=[r for r in rows if r['task']==task]
        for j,r in enumerate(q):
            pos=j//2+(.12 if j%2 else -.12)
            c=['#126965','#b24d29'][j%2]
            axes[i].plot([float(r['lo']),float(r['hi'])],[pos,pos],color=c,lw=2)
            axes[i].scatter(float(r['difference']),pos,c=c,s=30,label=(['Mean','Lower decile'][j] if j<2 else None))
        axes[i].set_yticks(range(4),['Narrow / mean','Narrow / grid','Broad / mean','Broad / grid'])
        axes[i].axvline(0,ls=':',lw=1,color='black')
        axes[i].set_title(['Pendulum','CartPole'][i])
        axes[i].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.12,1,1))
    fig.savefig('../charge.png',dpi=180)
if __name__=='__main__':
    make()
    if Path('pricing/tests.csv').exists():price()
