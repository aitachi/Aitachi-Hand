"""Paper figures. Read full-precision CSVs only."""
import matplotlib.pyplot as plt
import numpy as np,csv
from pathlib import Path
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110,'text.color':'#16354b','axes.labelcolor':'#16354b','axes.titleweight':'bold'})
def read(f):return list(csv.DictReader(Path(f).open()))
def save(key):
    plt.savefig('../'+key+'.png',dpi=195,bbox_inches='tight',facecolor='white')
    plt.close()
def forest(study,file,labels):
    s=read(study+'/tests.csv')
    cells=[('pendulum','0'),('pendulum','1'),('cart','0'),('cart','1')]
    fig,axes=plt.subplots(1,2,figsize=(9,3.95),layout='constrained')
    for i,(ax,ep) in enumerate(zip(axes,['mean','tail'])):
        for j,(k,d) in enumerate(cells):
            if j%2==0:ax.axhspan(3.5-j,4.5-j,color='#eff5f8',zorder=-2)
            for h,(ref,key) in enumerate(labels.items()):
                r=next(r for r in s if (r['task'],r['delay'],r['reference'],r['endpoint'])==(k,d,ref,ep))
                v,l,u=map(float,[r['estimate'],r['lo'],r['hi']])
                y=4-j+.19*((len(labels)-1)/2-h)
                ax.errorbar(v,y,xerr=[[v-l],[u-v]],color=['#00786f','#bd4b12','#4961bd','#912971'][h],fmt='os^D'[h],capsize=2,ms=4,lw=1.35,label=key if j==0 else None)
        ax.axvline(0,color='#233949',ls='--',lw=.85)
        ax.set_yticks([4,3,2,1],['Pendulum · now','Pendulum · lag','CartPole · now','CartPole · lag'] if not i else ['']*4)
        ax.set_title('Mean net return' if not i else 'Worst-decile net return')
        ax.grid(axis='x',alpha=.18)
        ax.tick_params(axis='x',labelsize=9)
        ax.set_xlabel('Candidate minus reference')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=len(labels),frameon=False,fontsize=9)
    save(file)
forest('latency','replication',{'time':'Time only','roots':'Average roots','neutral':'Neutral','fine':'Fine grid'})
forest('guard','projection',{'neutral':'Neutral','risk25':'Risk weight .25','risk08':'Risk weight .08'})
s=read('crossed/grid.csv')
X=np.array([float(r['change']) for r in s if r['reference']=='uniform' and r['endpoint']=='tail']).reshape(12,12)
fig,(a,b)=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
v=abs(X).max()
im=a.imshow(X,cmap='RdBu',vmin=-v,vmax=v)
a.set(xlabel='Test stream',ylabel='Calibration stream',title='A   Ant PPO tail contrast')
fig.colorbar(im,ax=a,shrink=.82)
s=[r for r in read('split/results.csv') if r['reference']=='uniform' and r['endpoint']=='tail']
y=np.arange(9)
for j,(k,key) in enumerate([('paired_reduction','Pilot allocation'),('crossed_fraction','Complete crossing')]):
    b.barh(y+.32*j,[float(r[k])*100 for r in s],height=.31,label=key,color=['#b74f1d','#00786f'][j])
b.set_yticks(y+.16,[r['cell'].replace('_',' ').title().replace('Ppo','PPO').replace('Sac','SAC').replace('Td3','TD3') for r in s],fontsize=9)
b.axvline(0,color='#153e54',lw=.8)
b.invert_yaxis()
b.set(xlabel='Variance reduction (%) vs respective controls',title='B   Two designs, different references')
b.legend(loc='lower center',bbox_to_anchor=(.5,-.4),frameon=False,ncol=2,fontsize=9)
save('axes')
