"""Recompute phase choices, matched bills, tail averages and simultaneous intervals."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import t
q=Path('phase')
for k,v in json.loads((q/'lock.json').read_text()).items():
    p=Path(k)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='cp936' if k=='phase.md' else 'utf8').encode()).hexdigest()==v
tests=[['task','algorithm','metric','estimate','lo','hi','wins']]
rows=[['task','algorithm','delay','profile','motor','arm','phase','mean','tail','bill','receipts']]
total=0
err=0.
for i,task in enumerate(['hopper','walker','ant']):
    for j,alg in enumerate(['ppo','sac','td3']):
        z=np.load(q/(task+'_'+alg+'.npz'))
        assert z['seed']==61300000+100000*i+10000*j
        val=z['val'].astype(float)
        y=z['y'].astype(float)
        assert val.shape==(2,3,16,100,3) and y.shape==(2,2,3,3,400,3)
        for a in [val,y]:
            assert np.isfinite(a).all()
            err=max(err,np.ptp(a[...,1],axis=-2).max())
            assert err<2e-6 and np.ptp(a[...,2],axis=-2).max()==0
            total+=a[...,0].size
        assert np.array_equal(y[0,...,2],y[1,...,2])
        r=val[...,0]
        picks=(r.mean(-1)+np.partition(r,9,axis=-1)[...,:10].mean(-1)).argmax(-1)
        np.testing.assert_array_equal(picks,z['picks'])
        r=y[...,0]
        cut=np.sort(r,axis=-1)[...,39]
        tail=cut-10*np.maximum(0,cut[...,None]-r).mean(-1)
        np.testing.assert_allclose(tail,np.partition(r,39,axis=-1)[...,:40].mean(-1),atol=1e-10)
        u=np.stack([r.mean(-1),tail,y[...,1].mean(-1),y[...,2].mean(-1)],-1)
        for l,s,m,a in np.ndindex(2,2,3,3):
            if picks[l,m]==0:
                np.testing.assert_array_equal(y[l,s,m,0],y[l,s,m,1])
            rows.append([task,alg,l,s+1,38100+m,['original','selected','random'][a],[0,picks[l,m],-1][a],*u[l,s,m,a]])
        d=(u[:,:,:,1,:2]-u[:,:,:,0,:2]).mean(1)
        print(task,alg,np.round(d.mean(1),5).tolist(),picks[1])
        for name,x in zip(['mean','tail'],d[1].T):
            w=t.ppf(1-.025/18,2)*x.std(ddof=1)/np.sqrt(3)
            tests.append([task,alg,name,x.mean(),x.mean()-w,x.mean()+w,(x>0).sum()])
for name,data in [('tests',tests),('cells',rows)]:
    with (q/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(data)
print('episodes',total,'bill discrepancy',err,'positive bounds',sum(x[4]>0 for x in tests[1:]))
