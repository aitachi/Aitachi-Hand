"""Run from synthesis. Two forced continuations, identical draws. No saved test sets during fitting."""
from pathlib import Path
import runpy,time
import numpy as np
import torch as t
m=runpy.run_path('risk/pricing.py')
D='cuda'
def branches(g,levels,seed,scenario='train',n=8):
    stage=t.arange(16,device=D).repeat_interleave(n)[None,:,None]
    def force(d):
        t.manual_seed(seed)
        calls=[]
        def rule(x):
            i=len(calls)
            calls.append(x[:,:,5:6])
            return t.where(stage==i,float(d),(levels[:,i:i+1]>x[:,:,5:6]).float())
        _,y,b=g['rollout'](16*n,scenario,rule)
        def select(x):
            return x.reshape(-1,16,16*n).gather(1,stage.transpose(1,2).expand(len(levels),1,-1)).reshape(-1,16,n)
        return -y.reshape(-1,16,n),b.reshape(-1,16,n),select(t.cat(calls,1)),select(g['alive'])
    a,b0,c,w=force(0)
    u,b1,_,_=force(1)
    mask=(c<levels)
    yes=t.where(mask,u,a)
    bill=t.where(mask,b1,b0)
    return a,u-w*c,w,yes,bill

def gain(a,b,w,eta,lam,prices):
    # Each row gives the pre-purchase advantage at each hypothetical fee.
    base=(1-lam)*(a-b)+10*lam*((a-eta).relu()-(b-eta).relu())
    y=(base*w).mean(-1,True)-(1-lam)*w.mean(-1,True)*prices
    over=(b-eta).unsqueeze(-1)
    return y-10*lam*(w.unsqueeze(-1)*((over+prices).relu()-over.relu())).mean(2)

def invert(curve,prices):
    j=(curve>0).sum(2,True).clamp(1,len(prices)-1)
    lo=curve.gather(2,j-1)
    hi=curve.gather(2,j)
    frac=(lo/(lo-hi).clamp_min(1e-12)).clamp(0,1)
    return prices[j-1]+frac*(prices[j]-prices[j-1])

@t.no_grad()
def fit(g,seed):
    levels=t.zeros(240,16,1,device=D)
    eta=t.ones(240,1,1,device=D)
    lam=g['arms']([.25,.25,.25,.25,0.,0.,0.,0.])
    window=g['arms']([8.,24.]*4)
    smooth=g['arms']([1.,1.,0.,0.]*2).bool()
    prices=t.linspace(0,.6,121,device=D)
    curve=t.zeros_like(levels)+prices*0
    trace=[]
    for i in range(147):
        a,b,w,f,bill=branches(g,levels,seed+i)
        v=gain(a,b,w,eta,lam,prices)
        rate=1/window.clamp_max(i+1)
        curve.lerp_(v,rate)
        levels=t.where(smooth,invert(curve,prices),levels.lerp(invert(v,prices),rate))
        eta.lerp_(t.quantile(f.flatten(1),.9,dim=1)[:,None,None],1/min(i+1,10))
        if i%20==0 or i==146:
            trace.append(g['stats'](-f.reshape(240,-1,1),bill.reshape(240,-1,1)).cpu().numpy())
    return levels,np.stack(trace)

def run():
    m['lock']('risk/branch',['risk/branch.md','risk/branch.py','risk/split/review.md','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    for i,k in enumerate(m['families']):
        start=time.time()
        seed=182910000+100000*i
        g=m['setup'](k,seed,1)
        levels,trace=fit(g,seed)
        ipw,oldtrace=m['fit'](g,seed)
        fits=m['search_controls'](g,seed)
        picks=np.stack([p for a,p in fits])
        policy=m['deploy'](g,seed,levels,picks)
        old=m['deploy'](g,seed,ipw,picks)
        np.testing.assert_array_equal(policy[:,8:],old[:,8:])
        data=np.concatenate([policy[:,:8],old],axis=1)
        assert np.isfinite(data).all()
        np.savez_compressed('risk/branch/'+k+'.npz',data=data,levels=levels.cpu().numpy(),ipw=ipw.cpu().numpy(),trace=trace,oldtrace=oldtrace,grid16=fits[1][0],grid8=fits[0][0],picks=picks)
        print(k,time.time()-start,flush=True)

if __name__=='__main__':run()
