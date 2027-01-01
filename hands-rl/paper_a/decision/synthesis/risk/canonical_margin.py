"""Post hoc top-k stability check for the source tables, independent of target rewards."""
from pathlib import Path
import csv,numpy as np
tasks=['hopper','walker','ant']
out=[['task','algorithm','k','critical_weight','unchanged_at_one']]
for task in tasks:
    for alg in ['ppo','sac','td3']:
        src=[np.load(f'data/{k}_{alg}.npz') for k in tasks if k!=task]
        def avg(key):return np.concatenate([x[key] for x in src]).astype(float).mean(0)[:15]
        c=np.linspace(.01,.18,171)
        base=avg('neutral')-c.mean()
        shift=avg('tail')-np.array([np.interp(c,np.arange(55)*.01,f).mean() for f in avg('charge')])
        codes=np.load(f'canonical/{task}_{alg}.npz')['codes']
        for k in range(1,15):
            m=np.argsort(-base)
            gaps=[(base[i]-base[j])/(shift[j]-shift[i]) for i in m[:k] for j in m[k:] if shift[j]>shift[i]]
            w=min(gaps,default=np.inf)
            same=codes[0,k]==codes[1,k]
            assert w!=1 and (w>1)==same
            out.append([task,alg,k,w,int(same)])
print(sum(r[3]>1 for r in out[1:]),len(out)-1)
with Path('canonical/margins.csv').open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(out)
