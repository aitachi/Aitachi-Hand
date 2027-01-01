from pathlib import Path
import numpy as np, csv
import matplotlib.pyplot as plt
q=Path('jack')
d=list(csv.DictReader((q/'diagnostics.csv').open()))
a=np.array([[float(r[k]) for k in ['empirical','H','J']] for r in d])
allrows=list(csv.DictReader((q/'tests.csv').open()))
rows=[r for r in allrows if r['reference']=='uniform']
fig,axes=plt.subplots(1,2,figsize=(9.4,4.25),gridspec_kw={'width_ratios':[1,1.3]})
for i,(name,c) in enumerate([('Hinge','#c05024'),('Delete-one','#096860')]):
    mask=(a[:,0]>0)&(a[:,i+1]>0)
    axes[0].scatter(a[mask,0],a[mask,i+1],s=9,alpha=.45,color=c,label=name)
    print('points',mask.sum())
ax=axes[0]
ax.set_xscale('log')
ax.set_yscale('log')
lo,hi=a[a>0].min(),a.max()
ax.plot([lo,hi],[lo,hi],color='#344756',linestyle=':',lw=1)
ax.set_xlabel('Variance across four pilots')
ax.set_ylabel('Average estimated variance')
ax.set_title('Pilot utility difference',fontsize=11)
ax.legend(frameon=False,fontsize=8)
ax=axes[1]
for j,color in enumerate(['#096860','#c05024']):
    delta=[float(r['estimate']) for r in rows[j::2]]
    ax.barh(np.arange(9)+.35*(j-.5),delta,.34,color=color,label=['Mean','Lower decile'][j])
ax.axvline(0,color='#344756',lw=.7)
ax.set_yticks(range(9),[r['task'].title()+' '+r['algorithm'].upper() for r in rows[::2]])
ax.invert_yaxis()
ax.set_title('J30 minus uniform',fontsize=11)
ax.set_xlabel('Net return difference')
ax.legend(loc='lower center',bbox_to_anchor=(.5,-.32),ncol=2,fontsize=8,frameon=False)
for ax in axes:
    ax.tick_params(labelsize=8)
    ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig('../jack.png',dpi=180)
methods=['J30','uniform','variance','H20','J20','H30']
v=list(csv.DictReader((q/'pairs.csv').open()))
def arr(h):return np.array([[float(r[f]) for f in ['n','choose','mean_change','tail_change','regret']] for r in v if r['method']==h])
x=arr('J30')
for h in methods[1:]:
    y=arr(h)
    change=(x[:,2:4]-y[:,2:4]).sum(1)
    print(h,'alloc and decision changes, better/worse',sum(x[:,0]!=y[:,0]),sum(x[:,1]!=y[:,1]),sum(change>0),sum(change<0))
for h in ('uniform','variance','H20'):
    z=np.array([float(r['estimate']) for r in allrows if r['reference']==h]).reshape(-1,2)
    print(h,'both up and down',sum((z>0).all(1)),sum((z<0).all(1)))
