from pathlib import Path
import csv,numpy as np,matplotlib.pyplot as plt
rows=list(csv.DictReader(Path('exchange/pairs.csv').open()))
labels=list(dict.fromkeys(r['task'].title()+' '+r['algorithm'].upper() for r in rows))
image=np.full((9,14),np.nan)
fig,ax=plt.subplots(figsize=(9,3.7))
for i,label in enumerate(labels):
    for k in range(1,15):
        subset=[r for r in rows if r['task'].title()+' '+r['algorithm'].upper()==label and int(r['k'])==k]
        if not subset:continue
        assert len(subset)==3
        image[i,k-1]=sum((float(r['mean_delta'])+float(r['tail_delta'])>0)!=bool(int(r['source'])) for r in subset)
        if int(subset[0]['stable']):ax.text(k-1,i,'S',color='white' if image[i,k-1] in (0,3) else '#193246',ha='center',va='center',weight='bold')
from matplotlib.colors import ListedColormap
cmap=ListedColormap(['#086961','#94cfbf','#ffbd87','#aa4228'])
cmap.set_bad('#e5ebef')
p=ax.imshow(image,cmap=cmap,vmin=-.5,vmax=3.5,aspect='auto')
ax.set_xticks(range(14),range(1,15))
ax.set_yticks(range(9),labels)
ax.set_xlabel('Number of promoted stages')
ax.set_title('Source disagreement with test preference out of three motors')
fig.colorbar(p,ax=ax,ticks=[0,1,2,3],pad=.02)
fig.tight_layout()
fig.savefig('../exchange.png',dpi=190)
