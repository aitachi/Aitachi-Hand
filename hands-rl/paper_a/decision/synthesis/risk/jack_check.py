"""Stress test the centered delete-one identity and its gap-based bound."""
import numpy as np
from jack import pilot_stats
from allocate import features
rng=np.random.default_rng(124899999)
for n in (10,20,30,40,60):
    k=n//10
    for case in range(4):
        x=rng.normal(size=(250,2,n,3))
        if case==1:x=np.round(x)
        if case==2:x[:]=2.
        if case==3:x[:,1]=x[:,0]
        direct=[]
        for i in range(n):
            y=np.delete(x,i,axis=2)
            t=0
            for scale in (1,2):
                r=y[...,0]-scale*y[...,1]
                a=np.sort(r,axis=-1)
                t+=.5*(r.mean(-1)+(a[...,:k-1].sum(-1)+.9*a[...,k-1])/(k-.1))
            direct.append(t)
        d=-(n-1)*np.stack(direct,-1)
        z=0.
        bound=0.
        for scale in (1,2):
            r=x[...,0]-scale*x[...,1]
            a=np.sort(r,axis=-1)
            gap=a[...,k]-a[...,k-1]
            c=a[...,k-1]+.9*gap
            z+=.5*(r+10*np.minimum(0,r-c[...,None]))
            bound+=.5*9*gap.sum(1)*np.sqrt(k/(n-1))
        np.testing.assert_allclose(d-d.mean(-1,keepdims=True),z-z.mean(-1,keepdims=True),atol=1e-10)
        j=(z[:,1]-z[:,0]).std(-1,ddof=1)
        h=features(x).sum(-1)
        assert np.all(abs(j-(h[:,1]-h[:,0]).std(-1,ddof=1))<=bound+1e-10)
        if n==20:np.testing.assert_allclose(j,pilot_stats(x)[:,2],atol=1e-10)
print('PASS 5000 paired arrays: direct centering and spacing bound, including ties')
