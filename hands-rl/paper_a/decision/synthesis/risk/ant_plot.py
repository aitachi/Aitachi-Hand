from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
q=Path('antfresh')
a=np.load(q/'evaluation.npz')['standard']
fig,ax=plt.subplots(1,2,figsize=(9.2,3.8))
for i,color in enumerate(['#0b6b61','#bf542c','#3d6096']):
    seed=48210+i
    trace=np.load(q/f'motor{seed}.npz')['trace']
    ax[0].plot(trace[:,0]/1000,trace[:,2],color=color,label=str(seed),lw=1.8)
    y=a[i,:,1,0]-a[i,:,0,0]
    ax[1].scatter(i+np.random.default_rng(seed).uniform(-.14,.14,32),y,color=color,s=10,alpha=.5)
    ax[1].scatter(i,y.mean(),color='#182843',s=42,marker='D')
    print(seed,'mask minus full return',y.mean(),np.median(y),sum(y>0),sum(y<0))
ax[0].legend(frameon=False,fontsize=8)
ax[0].set_title('Training return, last 100 episodes')
ax[0].set_xlabel('Environment steps (thousands)')
ax[1].set_title('Masked minus full test return')
ax[1].set_xticks([0,1,2],[48210,48211,48212])
ax[1].set_xlabel('Training seed')
for axis in ax:
    axis.axhline(0,color='#35445b',lw=.7)
    axis.spines[['top','right']].set_visible(False)
fig.tight_layout()
fig.savefig('../antfresh.png',dpi=180)
