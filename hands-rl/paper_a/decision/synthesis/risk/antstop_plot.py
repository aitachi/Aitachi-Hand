from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def rows(name):
    with Path('antstop',name+'.csv').open() as f:
        return {(r['lag'],r['sigma'],r['reference'],r.get('endpoint')):r for r in csv.DictReader(f)}

tests,volume = rows("tests"),rows("volume")
fig,axes = plt.subplots(1,2,figsize=(10.5,4.05),sharex=True,sharey=True)
ink = "#17354A"
palette = ['#007769','#3363a2','#ae4920']
refs = ['source','grid','never']
legend = ['Source threshold','Local fixed time','Never measure']
cells = [(str(l),str(s)) for l in [0,1] for s in [0.,.4]]
for ax,key,title in zip(axes,['mean','tail'],['Mean net return','Worst 10% of returns']):
    ax.axvline(0,c=ink,lw=1,alpha=.65)
    for y in (0.5,2.5):
        ax.axhspan(y-.94,y-.06,color='#f2f6f7',zorder=-2)
    for i,(lag,sig) in enumerate(cells):
        for k,ref in enumerate(refs):
            t = tests[lag,sig,ref,key]
            x,l,h = [float(t[q]) for q in ['difference','lower','upper']]
            raw = float(volume[lag,sig,ref,None][key+'_inf'])
            y = 3-i+(1-k)*.238
            col = palette[k]
            ax.plot([x,raw],[y,y],color=col,ls=":",lw=1.2)
            ax.plot([l,h],[y,y],color=col,lw=2)
            if k!=1:
                ax.scatter(raw,y,s=26,facecolor='white',edgecolor=col,lw=1.4,zorder=3)
            ax.scatter(x,y,s=32,color=col,zorder=4)
    ax.set_yticks([3,2,1,0],['Now  ·  clean','Now  ·  shock','Lag 1  ·  clean','Lag 1  ·  shock'])
    ax.set_ylim(-.48,3.48)
    ax.set_title(title,color=ink,fontsize=13,fontweight='bold',loc='left')
    ax.grid(axis='x',lw=.5,alpha=.4)
    ax.tick_params(colors=ink,length=0,pad=5)
    ax.spines[:].set_visible(False)
fig.subplots_adjust(left=.15,right=.98,wspace=.09,top=.87,bottom=.255)
fig.legend([Line2D([],[],color=c,lw=2,marker='o') for c in palette], legend,
           loc='lower center',bbox_to_anchor=(.55,.073),ncol=3,frameon=False,labelcolor=ink,fontsize=10.4)
fig.text(.55,.038,'Local threshold minus reference    /    solid: 200 starts with calibration    /    open: online only',color=ink,ha='center',fontsize=10.5)
fig.savefig('../ant_bill.png',dpi=190,bbox_inches='tight',pad_inches=.09)
