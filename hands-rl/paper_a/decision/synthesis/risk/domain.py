"""Separate training quantiles without revealing the domain at deployment."""
import runpy,inspect,types
from pathlib import Path
import torch as t
import numpy as np
import physics
r=runpy.run_path('risk/gravity.py')
m,a=r['m'],r['a']
D='cuda'
def environment(seed,f):
    g=m['setup']('pendulum',seed,0)
    ns=inspect.unwrap(g['rollout']).__globals__
    if f=='mix':
        src=inspect.getsource(physics.pendulum)
        d={}
        exec(src.replace('15*xp.sin','15*(.7+.6*(xp.arange(x.shape[1],device=x.device)%2)[None,:,None])*xp.sin'),d)
        ns['physics']=types.SimpleNamespace(pendulum=d['pendulum'])
    else:ns['physics']=r['altered'](f)
    return g
def quantiles(y):
    by=y.reshape(240,-1,2)
    sep=t.quantile(by,.9,dim=1,keepdim=True)
    pool=t.quantile(y.flatten(1),.9,dim=1)[:,None,None]
    return t.cat([sep[:60],pool[60:120].expand(-1,-1,2),sep[120:]])
def optimize(g,seed):
    lam=g['arms']([.25,.25,.25,.25,0.,0.,.50,.50])
    window=g['arms']([8.,24.]*4)
    levels=t.zeros(240,16,3,device=D)
    eta=t.ones(240,1,2,device=D)
    prices=t.linspace(0,.6,121,device=D)
    curve=levels.unsqueeze(-1)*prices
    checks=[];logs=[]
    for i in range(147):
        x,b,w,idx,y,cost=a['pair'](g,levels,seed+i)
        checks.append(x[0,0,:4].clone())
        v=a['conditional'](x,b,w,idx,eta.repeat(1,1,4),lam,prices,2*t.ones_like(lam),t.zeros_like(lam,dtype=t.bool))
        curve.lerp_(v,1/window.clamp_max(i+1).unsqueeze(-1))
        levels=a['invert'](curve.flatten(1,2),prices).reshape_as(levels)
        eta.lerp_(quantiles(y),1/min(i+1,10))
        if i%20==0 or i==146:logs.append(g['stats'](-y.reshape(240,-1,1),cost.reshape(240,-1,1)).cpu().numpy())
    chk=t.stack(checks).cpu().numpy()
    assert len(np.unique(chk,axis=0))==147
    assert t.equal(eta[60:120,:,0],eta[60:120,:,1])
    return levels,eta.cpu().numpy(),chk,np.stack(logs)
def caps(picks):
    step=t.tensor(picks//16+1,device=D).reshape(60,1,1)
    price=t.tensor(.2*(picks%16+1)/16,dtype=t.float32,device=D).reshape(60,1,1)
    limit=t.nextafter(price,t.full_like(price,1.))
    return t.where(t.arange(16,device=D)[None,:,None]<step,limit,0.).expand(-1,-1,3)
def evaluate(seed,l,other):
    scores=[]
    for j,f in enumerate(['mix',.75,.8,1.,1.2]):
        g=environment(seed,f)
        vals=[]
        for lv in (l,other):
            y,c=a['simulate'](g,lv,seed+2000000+j,'nominal',2000)
            stats=g['stats'](y,c).reshape(8,30,3)
            if j==0:
                stats[:,:,1]=y.reshape(240,1000,2).topk(100,dim=1,largest=False).values.mean((1,2)).reshape(8,30)
            vals.append(stats.cpu().numpy())
        scores.append(np.concatenate([vals[0],vals[1][:6]]))
    return np.stack(scores)

if __name__=='__main__':
    m['m']['lock']('risk/domain',['risk/domain.md','risk/domain.py','risk/gravity/review.md','risk/gravity.py','risk/latency.py','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    for block in [0,1]:
        seed=263910000+block*50000
        mix=environment(seed,'mix')
        nominal=environment(seed,1.)
        l,eta,chk,trace=optimize(mix,seed)
        nl,nt,nc=a['optimize'](nominal,seed)
        g,p=m['m']['search_controls'](mix,seed)[1]
        gn,pn=m['m']['search_controls'](nominal,seed)[1]
        other=t.cat([nl[:60],caps(p),caps(pn),nl[:60]])
        scores=evaluate(seed,l,other)
        np.savez_compressed(f'risk/domain/b{block}.npz',seed=seed,levels=l.cpu().numpy(),other=other.cpu().numpy(),eta=eta,checks=chk,trace=trace,nominal_trace=nt,nominal_checks=nc,grid=g,grid_nominal=gn,pick=p,pick_nominal=pn,data=scores)
        print('block',block,flush=True)
