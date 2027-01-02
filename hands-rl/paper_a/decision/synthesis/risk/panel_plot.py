"""A171.4. Conditional intervals for the predeclared comparison."""
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

with Path('panel/tests.csv').open() as f:
    data = {(int(r['lag']),float(r['sigma']),r['reference'],r['endpoint']):
            [float(r[k]) for k in ('difference','lower','upper')] for r in csv.DictReader(f)}
fig,axes = plt.subplots(1,2,figsize=(10.6,3.8),sharey=True)
colors = ['#2665a0','#007764','#b04216']
keys = ['flat','grid','never']
labels = ['One batch, 60 readings','Two batches, fixed times only','No purchase']
ink = '#133a4d'
for ax,key,title in zip(axes,['mean','tail'],['Mean return','Lower 10% of the mixture']):
    for y in [1,3]:
        ax.axhspan(y-.46,y+.46,color='#edf4f6',zorder=-3)
    ax.axvline(0,lw=1.2,color=ink)
    for c in range(4):
        for j,(ref,col) in enumerate(zip(keys,colors)):
            x,l,h = data[c//2,.4*(c%2),ref,key]
            y = 3-c+(1-j)*.235
            ax.plot([l,h],[y,y],color=col,linewidth=2.0)
            ax.scatter(x,y,color=col,s=32,zorder=4)
    ax.set_ylim(-.49,3.49)
    ax.set_title(title,color=ink,fontsize=13,fontweight='bold',loc='left')
    ax.set_yticks([3,2,1,0],['Now · clean','Now · shock','Lag 1 · clean','Lag 1 · shock'])
    ax.tick_params(colors=ink,length=0,pad=6)
    ax.grid(axis='x',lw=.5,alpha=.45)
    ax.spines[:].set_visible(False)
    ax.set_xticks([-.05,0,.05,.1] if key=='mean' else [-.3,-.2,-.1,0,.1,.2,.3])
fig.subplots_adjust(left=.14,right=.98,top=.89,wspace=.12,bottom=.245)
fig.text(.55,.093,'Confirmation minus reference, net of calibration and online charges',ha='center',color=ink,fontsize=11)
fig.legend([Line2D([],[],color=c,lw=2,marker='o') for c in colors],labels,loc='lower center',
           bbox_to_anchor=(.55,-.045),ncol=3,labelcolor=ink,frameon=False,fontsize=10.5)
fig.savefig('../panel_gain.png',dpi=190,bbox_inches='tight',pad_inches=.075)
