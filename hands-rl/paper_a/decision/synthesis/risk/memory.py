"""Independent observer audit. Run from synthesis. No optimizer calls."""
import numpy as np,itertools,csv,runpy,torch as t
import physics
from pathlib import Path
r=runpy.run_path('risk/gravity.py')
root=Path('risk/memory')
def init(u,pend,fast):
    x,v,h,w=2*u[:4]-1
    return .05*x,.05*v,(.3 if pend else .05)*h,(1 if pend else .65)*(1.6 if fast else 1.)*w
def recover(pend,scale,x,h,oldx,oldh,oldaction):
    if pend:return np.zeros_like(x),(h-oldh)/.05
    v=(x-oldx)/.02
    w=(h-oldh)/.02
    sine=np.sin(oldh)
    cosine=np.cos(oldh)
    force=(20*oldaction-10+.05*w*w*sine)/1.1
    angular=(9.8*scale*sine-force*cosine)/(.5*(4/3-.1*cosine**2/1.1))
    return v+.02*(force-.05*angular*cosine/1.1),w+.02*angular
def run(u,pend,lag,mode,scale,memory=False,noise=None):
    p=r['altered'](scale)
    x,v,h,w=init(u,pend,mode=='fast')
    live=np.ones_like(h)
    oldv=oldw=0.
    loss=bill=0.
    actions=[]
    error=0.
    for j in range(16):
        pos=x if noise is None else x+noise[j,0]
        ang=h if noise is None else h+noise[j,1]
        if j and memory:
            vc,wc=recover(pend,scale,pos,ang,oldx,oldh,act)
            error=max(error,np.max(abs(wc-w)*live),0 if pend else np.max(abs(vc-v)*live))
        else:vc,wc=v,w
        usedv,usedw=(oldv,oldw) if lag else (vc,wc)
        oldv,oldw=vc,wc
        oldx,oldh=pos,ang
        if not memory or not j:bill=bill+live*(.01+.09*u[4+j])*(2 if mode=='expensive' else 1.)
        if pend:
            act=np.clip(-6*h-2*usedw,-2,2)
            h,w,c=p.pendulum(h,w,act,np)
            loss=loss+c
        else:
            act=(h+.22*usedw+.015*x+.025*usedv>0).astype(float)
            x,v,h,w=p.cart(x,v,h,w,act,np)
            loss=loss+live*(8*h*h+.02*w*w+.02*x*x)+(1-live)
            actions.append(act*live)
            live=live*((abs(x)<=2.4)&(abs(h)<=.20943951023931953))
            x,v,h,w=[z*live for z in (x,v,h,w)]
        if pend:actions.append(act)
    return np.stack([-loss-bill,bill,loss]),np.stack(actions),error
def parity():
    for pend,lag in itertools.product([True,False],[0,1]):
        g=r['m']['setup']('pendulum' if pend else 'cart',277000000,lag)
        for mode in ['nominal','expensive','fast']:
            t.manual_seed(277000000)
            old=g['uni']
            samples=[]
            def record(n):
                z=old(n)
                samples.append(z[0,:,0].cpu().numpy().astype(float))
                return z
            g['uni']=record
            _,y,c=g['rollout'](128,mode,lambda s:t.ones_like(s[:,:,:1]))
            g['uni']=old
            assert len(samples)==36
            u=np.stack(samples[:4]+samples[4::2])
            ref=run(u,pend,lag,mode,1.)[0]
            np.testing.assert_allclose(ref[1],c[0,:,0].cpu().numpy(),atol=2e-6)
            np.testing.assert_allclose(ref[0],y[0,:,0].cpu().numpy(),atol=5e-5,rtol=1e-5)
def score(x):
    a=np.sort(x[0])
    d=len(a)/10
    n=int(d)
    return np.array([x[0].mean(),(a[:n].sum()+(d-n)*a[n])/d,x[1].mean(),x[2].mean()])
def audit():
    parity()
    rows=[['task','lag','profile','gravity','seed','observer','max_error','changed_paths','max_action_gap','physical_max_abs','mean_gain','tail_gain','bill_change','loss_change']]
    for i,(pend,lag,mode,scale) in enumerate(itertools.product([True,False],[0,1],['nominal','expensive','fast'],[.8,1.,1.2])):
        seed=277910000+i
        rng=np.random.default_rng(seed)
        u=rng.random((20,4096))
        y,act,_=run(u,pend,lag,mode,scale)
        records=[y]
        for key,noise in [('ideal',None),('noisy',rng.normal(0,.001,size=(16,2,4096)))]:
            x,other,err=run(u,pend,lag,mode,scale,True,noise)
            gap=abs(act-other)
            records.append(x)
            rows.append(['pendulum' if pend else 'cart',lag,mode,scale,seed,key,err,(gap.max(0)>1e-10).sum(),gap.max(),abs(x[2]-y[2]).max(),*(score(x)-score(y))])
        np.savez_compressed(root/f'cell{i:02d}.npz',scores=np.stack(records),seed=seed)
    with (root/'summary.csv').open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
    for j in [1,2]:
        a=np.array([x[6:] for x in rows[j::2]])
        print('min',a.min(0),'max',a.max(0),'paths',a[:,1].sum())
if __name__=='__main__':
    r['m']['m']['lock']('risk/memory',['risk/memory.md','risk/memory.py','risk/domain/review.md','risk/gravity.py','risk/latency.py','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    audit()
