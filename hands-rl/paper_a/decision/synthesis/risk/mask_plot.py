from pathlib import Path
import numpy as np,csv,matplotlib.pyplot as plt
q=Path('antmask')
data=[]
fig,axes=plt.subplots(1,2,figsize=(9,3.6))
for i in range(3):
    x=np.load(q/f'standard{i}.npz')['result'][...,0]
    mean=x.mean(0)
    tail=np.sort(x,axis=0)[:10].mean(0)
    color=['#166d62','#bc4b2d','#416391'][i]
    for ax,y in zip(axes,[mean,tail]):
        ax.plot(np.arange(3),y[:3],'-o',color=color,label=str(48210+i))
    for old,new in [(0,1),(1,2),(3,4)]:
        d=x[:,new]-x[:,old]
        lo=d[np.argsort(x[:,new])[:10]].mean()
        hi=d[np.argsort(x[:,old])[:10]].mean()
        change=tail[new]-tail[old]
        assert lo<=change+1e-10 and change<=hi+1e-10
        data.append([48210+i,old,new,lo,change,hi])
for ax,title in zip(axes,['Mean return','Worst-decile return']):
    ax.set_xticks(range(3),['Full / full','Full / masked','Masked / masked'])
    ax.tick_params(labelsize=8)
    ax.set_title(title)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('Training / evaluation contact input',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.10,1,1))
fig.savefig('../antmask.png',dpi=180)
with (q/'bounds.csv').open('w',newline='') as f:
    csv.writer(f,lineterminator='\n').writerows([['seed','old','new','new_set_lower','tail_change','old_set_upper']]+data)
print(np.asarray(data).round(3))
print('seconds',sum(np.load(q/f'motor{i}.npz')['trace'][-1,-1] for i in range(48210,48213)))
