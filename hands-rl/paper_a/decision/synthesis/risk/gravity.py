"""Evaluate existing validation-selected policies only. Run from synthesis."""
import runpy,inspect,types
import numpy as np, torch as t,physics
from pathlib import Path
m=runpy.run_path('risk/latency.py')
a=m['a']
def altered(factor):
    src=inspect.getsource(physics.pendulum)+inspect.getsource(physics.cart)
    assert src.count('15*xp.sin')==src.count('9.8*s')==1
    ns={}
    exec(src.replace('15*xp.sin',str(15*factor)+'*xp.sin').replace('9.8*s',str(9.8*factor)+'*s'),ns)
    p=types.SimpleNamespace(cart=ns['cart'],pendulum=ns['pendulum'])
    x,v,h,w=np.random.default_rng(5718).uniform(-.3,.3,(4,500))
    y=p.pendulum(x,v,w,np)
    np.testing.assert_allclose(y[1],v+.05*(15*factor*np.sin(x)+3*w))
    for d in [0.,1.]:
        y=p.cart(x,v,h,w,d,np)
        f=20*d-10+.05*w*w*np.sin(h)
        expected=(1.1*factor*9.8*np.sin(h)-np.cos(h)*f)/(.5*(1.1*4/3-.1*np.cos(h)**2))
        np.testing.assert_allclose(y[3],w+.02*expected,atol=1e-12)
    return p
def evaluate(g,l,picks,seed):
    y,c=a['simulate'](g,l,seed,'nominal',2000)
    values=g['stats'](y,c).reshape(8,30,3)
    step=t.tensor(picks//16+1,device='cuda').reshape(60,1,1).repeat(4,1,1)
    price=t.tensor(.2*(picks%16+1)/16,dtype=t.float32,device='cuda').reshape(60,1,1).repeat(4,1,1)
    def rule(x):return ((x[:,:,6:7]>1-step/16)&(x[:,:,5:6]<=price)).float()
    grid=m['m']['evaluate'](g,'nominal',rule,seed,2000)[:2]
    limit=t.nextafter(price,t.full_like(price,1.))
    levels=t.where(t.arange(16,device='cuda')[None,:,None]<step,limit,0.).expand(-1,-1,3)
    y,c=a['simulate'](g,levels,seed,'nominal',2000)
    np.testing.assert_array_equal(grid,g['stats'](y,c).reshape(8,30,3)[:2].cpu().numpy())
    return np.concatenate([values.cpu().numpy(),grid])
if __name__=='__main__':
    files=['risk/gravity.md','risk/gravity.py','risk/guard/review.md','risk/latency.py','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py']
    m['m']['lock']('risk/gravity',files)
    for i,k in enumerate(['pendulum','cart']):
        for lag in [0,1]:
            for b in range(2):
                tag=f'{k}{lag}{b}'
                z=np.load(f'risk/latency/{tag}.npz')
                g=m['setup'](k,int(z['seed']),lag)
                l=t.tensor(z['levels'],device='cuda')
                standard=evaluate(g,l,z['picks'][1],int(z['seed'])+2000001)
                np.testing.assert_array_equal(standard,z['data'][1,:10])
                globals_=inspect.unwrap(g['rollout']).__globals__
                old=globals_['physics']
                out=[]
                for h,factor in enumerate([.8,1.2]):
                    seed=251910000+i*1000000+lag*200000+b*50000+h*10000
                    results=[]
                    for x in [1.,factor]:
                        globals_['physics']=altered(x)
                        results.append(evaluate(g,l,z['picks'][1],seed))
                    globals_['physics']=old
                    np.testing.assert_array_equal(results[0],evaluate(g,l,z['picks'][1],seed))
                    out.append(results)
                np.savez_compressed(f'risk/gravity/{tag}.npz',data=np.stack(out))
                print(tag,flush=True)
