"""Angle-stratified policy improvement, 16-stage paired resets."""
import runpy,time
from pathlib import Path
import torch as t
import numpy as np
m=runpy.run_path('risk/pricing.py')
invert=runpy.run_path('risk/branch.py')['invert']
D='cuda'
def simulate(g,levels,seed,scenario,n,forced=None):
    t.manual_seed(seed)
    calls=[]
    edges=(.06,.16) if g['pend'] else (.02,.04)
    if forced is not None:
        assert n%16==0
        stage=t.arange(16,device=D).repeat_interleave(n//16)[None,:,None]
    def rule(x):
        j=len(calls)
        h=x[:,:,3]/3
        idx=(h>=edges[0]).long()+(h>=edges[1]).long()
        gate=levels[:,j].gather(1,idx)[:,:,None]
        order=(gate>x[:,:,5:6]).float()
        calls.append((idx,order.squeeze(-1),x[:,:,5]))
        return order if forced is None else t.where(stage==j,float(forced),order)
    _,r,c=g['rollout'](n,scenario,rule)
    if forced is None:return r,c
    def select(x):
        return x.reshape(-1,16,n).gather(1,stage.transpose(1,2).expand(len(levels),1,-1)).reshape(-1,16,n//16)
    return [-r.reshape(-1,16,n//16),c.reshape(-1,16,n//16),select(g['alive'])]+[select(t.stack(col,1)) for col in zip(*calls)]

def pair(g,levels,seed,scenario='train',audit=False,n=128):
    a,b0,w,idx,order,price=simulate(g,levels,seed,scenario,n,0)
    u,b1,v,j,o,p=simulate(g,levels,seed,scenario,n,1)
    y=t.where(order.bool(),u,a)
    cost=t.where(order.bool(),b1,b0)
    if audit:
        for l,r in [(w,v),(idx,j),(order,o),(price,p)]:assert t.equal(l,r)
        r,c=simulate(g,levels,seed,scenario,n)
        assert t.equal(r.flatten(1),-y.flatten(1)) and t.equal(c.flatten(1),cost.flatten(1))
    return a,u-w*price,w,idx,y,cost

def conditional(a,b,w,idx,eta,lam,prices,prior,timed):
    raw=((1-lam)*(a-b)+10*lam*((a-eta).relu()-(b-eta).relu()))
    over=(b-eta).unsqueeze(-1)
    gain=raw.unsqueeze(-1)-(1-lam.unsqueeze(-1))*prices-10*lam.unsqueeze(-1)*((over+prices).relu()-over.relu())
    mask=(idx[:,:,None,:]==t.arange(3,device=D)[None,None,:,None]).float()
    mask=t.where(timed.unsqueeze(-1),1.,mask+prior.unsqueeze(-1)/a.shape[-1])
    # Common scale across mini-batches preserves the per-bin live mass.
    weight=(mask*w.unsqueeze(2))/a.shape[-1]
    return t.matmul(weight,gain)

def params(g,which):
    return [g['arms'](np.repeat(x,2).tolist()) for x in which]
def optimize(g,seed,variant=0):
    # time-only, root averaging and neutral use exactly the same exogenous noise.
    lam,prior,timed,roots=params(g,([.25,.25,.25,0.],[2.,0.,2.,2.],[0.,1.,0.,0.],[0.,0.,1.,0.]) if not variant else
                                      ([.25]*4,[0.,8.,2.,0.],[0.,0.,0.,1.],[0.]*4))
    window=g['arms']([8.,24.]*4)
    levels=t.zeros(240,16,3,device=D)
    prices=t.linspace(0,.6,121,device=D)
    eta=t.ones(240,1,1,device=D)
    curve=levels[:,:,:,None]*prices
    def threshold(v):return invert(v.flatten(1,2),prices).reshape_as(levels)
    logs=[]
    draws=[]
    for i in range(147):
        a,b,w,idx,y,cost=pair(g,levels,seed+i)
        draws.append(a[0,0,:4].clone())
        v=conditional(a,b,w,idx,eta,lam,prices,prior,timed.bool())
        rate=1/window.clamp_max(i+1)
        curve.lerp_(v,rate.unsqueeze(-1))
        levels=t.where(roots.bool(),levels.lerp(threshold(v),rate),threshold(curve))
        eta.lerp_(t.quantile(y.flatten(1),.9,dim=1)[:,None,None],1/min(i+1,10))
        if i%20==0 or i==146:logs.append(g['stats'](-y.reshape(240,-1,1),cost.reshape(240,-1,1)).cpu().numpy())
    samples=t.stack(draws).cpu().numpy()
    assert len(np.unique(samples,axis=0))==147
    return levels,np.stack(logs),samples
def evaluate(g,levels,seed):
    x=[]
    for j,k in enumerate(['valid','nominal','expensive','fast','triple','late']):
        r,c=simulate(g,levels,seed+2000000+j,k,2000)
        x.append(g['stats'](r,c).reshape(8,30,3).cpu().numpy())
    return np.stack(x)
def run():
    m['lock']('risk/angle',['risk/angle.md','risk/angle.py','risk/branch/review.md','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    for j,k in enumerate(m['families']):
        start=time.time()
        seed=204910000+j*100000
        g=m['setup'](k,seed,1)
        a,ta,da=optimize(g,seed)
        b,tb,db=optimize(g,seed,1)
        t.testing.assert_close(a[:120],b[120:],rtol=0,atol=0)
        assert t.equal(a[60:120],a[60:120,:,:1].expand_as(a[60:120]))
        fits=m['search_controls'](g,seed)
        picks=np.stack([p for _,p in fits])
        x=evaluate(g,a,seed)
        y=evaluate(g,b,seed)
        grid=m['deploy'](g,seed,a[:,:,:1],picks)
        np.testing.assert_array_equal(x[:,2:4],grid[:,2:4])
        np.testing.assert_array_equal(x[:,:4],y[:,4:])
        data=np.concatenate([x,y[:,:4],grid[:,12:14],grid[:,8:10]],1)
        np.savez_compressed('risk/angle/'+k+'.npz',levels=a.cpu().numpy(),extra=b.cpu().numpy(),trace=ta,extra_trace=tb,training_checks=np.stack([da,db]),data=data,picks=picks,grid8=fits[0][0],grid16=fits[1][0])
        print(k,time.time()-start,flush=True)
if __name__=='__main__':run()
