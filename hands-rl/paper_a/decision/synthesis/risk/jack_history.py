"""Retrospective sensitivity only. The A169.8 failures informed this design."""
from jack import choose
import numpy as np,csv
from pathlib import Path
rows=[['task','algorithm','motor','reference','mean','tail']]
for f in sorted(Path('allocation').glob('*.npz')):
    z=np.load(f)
    test=z['test']
    u=0
    for s in [1,2]:
        r=test[...,0]-s*test[...,1]
        u=u+.5*np.stack([r.mean(-1),np.sort(r,axis=-1)[...,:30].mean(-1)],-1)
    g=u[:,:,1]-u[:,:,0]
    decisions=np.array([[choose(x,z['pairs'])[1] for x in b] for b in z['bank']])
    np.testing.assert_array_equal(decisions[:,:,[1,2,3]],z['act'][:,:,[1,2,0]])
    for i,name in [(1,'uniform'),(3,'H20')]:
        v=((decisions[:,:,0]-decisions[:,:,i])[...,None]*g[None]).mean((0,2))
        for m,x in enumerate(v):rows.append([*f.stem.split('_'),38100+m,name,*x])
        if f.stem=='ant_ppo':print(name,'ant_ppo',v.mean(0))
for name in ['uniform','H20']:
    r=np.array([x[-2:] for x in rows[1:] if x[3]==name]).reshape(9,3,2).mean(1)
    print(name,'equal-cell',r.mean(0),'both better',sum((r>0).all(1)),'both worse',sum((r<0).all(1)))
with open('jack/retrospective.csv','w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
