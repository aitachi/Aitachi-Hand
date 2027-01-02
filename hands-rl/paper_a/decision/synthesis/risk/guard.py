"""Two value curves per continuation. Execute from synthesis."""
import runpy,time
import torch as t
import numpy as np
m=runpy.run_path('risk/latency.py')
a=m['a']
D='cuda'
delta=(2*.09*.0025/16)**.5
def fit(g,seed):
    lam=g['arms']([.25,.25,0.,0.,.25,.25,.08,.08])
    window=g['arms']([8.,24.]*4)
    levels=t.zeros(240,16,3,device=D)
    eta=t.ones(240,1,1,device=D)
    prices=t.linspace(0,.6,121,device=D)
    curve=levels.unsqueeze(-1)*prices
    control=curve[:60].clone()
    history=[];checks=[];maxima=[]
    def root(c):return a['invert'](c.flatten(1,2),prices).reshape(-1,16,3)
    for i in range(147):
        x,b,w,idx,y,cost=a['pair'](g,levels,seed+i)
        checks.append(x[0,0,:4].clone())
        args=[x,b,w,idx,eta,lam,prices,2*t.ones_like(lam),t.zeros_like(lam,dtype=t.bool)]
        v=a['conditional'](*args)
        args=[z[:60] if z.ndim>1 else z for z in args]
        args[5]=t.zeros_like(args[5])
        neutral=a['conditional'](*args)
        rate=1/window.clamp_max(i+1).unsqueeze(-1)
        curve.lerp_(v,rate)
        control.lerp_(neutral,rate[:60])
        levels=root(curve)
        anchor=root(control)
        move=levels[:60]-anchor
        levels[:60]=anchor+move.clamp(-delta,delta)
        eta.lerp_(t.quantile(y.flatten(1),.9,dim=1)[:,None,None],1/min(i+1,10))
        maxima.append((levels[:60]-anchor).abs().amax())
        if i==0:
            t.testing.assert_close(anchor,levels[60:120],rtol=1e-5,atol=1e-6)
            assert t.equal(anchor+move.clamp(0.,0.),anchor)
        if i%20==0 or i==146:history.append(g['stats'](-y.reshape(240,-1,1),cost.reshape(240,-1,1)).cpu().numpy())
    samples=t.stack(checks).cpu().numpy()
    bound=t.stack(maxima).cpu().numpy()
    assert len(np.unique(samples,axis=0))==147 and bound.max()<=delta+1e-6
    return levels,dict(final_eta=eta.cpu().numpy(),checks=samples,bound=bound,anchor=anchor.cpu().numpy(),move=move.cpu().numpy(),trace=np.stack(history))
if __name__=='__main__':
    m['m']['lock']('risk/guard',['risk/guard.md','risk/guard.py','risk/latency/review.md','risk/latency.py','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    for i,k in enumerate(['pendulum','cart']):
        for lag in [0,1]:
            for b in range(2):
                seed=238910000+i*1000000+lag*200000+b*50000
                g=m['setup'](k,seed,lag)
                l,extra=fit(g,seed)
                data=a['evaluate'](g,l,seed)
                transfer=a['evaluate'](m['setup'](k,seed,1-lag),l,seed)
                np.testing.assert_array_equal(data[-1],transfer[-1])
                np.savez_compressed(f'risk/guard/{k}{lag}{b}.npz',levels=l.cpu().numpy(),seed=seed,data=data,transfer=transfer,**extra)
                print(k,lag,b,flush=True)
