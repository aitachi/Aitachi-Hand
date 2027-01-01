"""Diagnostic of the surrogate only. No alternative policy is evaluated on test returns."""
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad
from allocate import features,expected,dp
rng=np.random.default_rng(112899999)
for _ in range(100):
    g=rng.uniform(-1,1)
    sd=rng.uniform(.3,4)
    i=rng.integers(1,5)
    s=sd*np.sqrt(1/20-1/(20+10*i))
    exact=quad(lambda z:(s*z-abs(g))*norm.pdf(z),abs(g)/s,np.inf)[0]
    np.testing.assert_allclose(expected(np.array([g]),np.array([sd]))[0,i],exact,atol=1e-10)
for _ in range(100):
    g=rng.uniform(.01,.4)
    sd=rng.uniform(.5,4)
    m=rng.uniform(5,45)
    def ev(a):
        s=sd*np.sqrt(1/20-1/(20+a))
        z=g/s
        return s*norm.pdf(z)-g*norm.sf(z)
    s=sd*np.sqrt(1/20-1/(20+m))
    second=ev(m+.01)+ev(m-.01)-2*ev(m)
    if abs(second)>1e-13:assert (second>0)==((g/s)**2>1+4*m/20)
counts=[]
for path in sorted(Path('allocation').glob('*.npz')):
    z=np.load(path)
    for b,k in np.ndindex(4,3):
        y=features(z['bank'][b,k,:,:,:20]).sum(-1)
        d=y[:,1]-y[:,0]
        rewards=expected(d.mean(-1),d.std(-1,ddof=1))
        n=len(d)
        optimum=(dp(rewards)-20)//10
        greedy=np.zeros(n,int)
        for _ in range(2*n):
            marginal=np.diff(rewards,axis=1)
            g=np.where(greedy<4,marginal[np.arange(n),greedy.clip(max=3)],-np.inf)
            greedy[np.argmax(g)]+=1
        v=lambda idx:rewards[np.arange(n),idx].sum()
        diff=v(optimum)-v(greedy)
        assert diff>=-1e-12
        counts.append(diff)
print('quadrature and curvature pass, greedy surrogate losses above 1e-10',sum(x>1e-10 for x in counts),len(counts),max(counts))
