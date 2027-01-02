"""Compare a frozen restricted angle policy with an observer using past positions."""
from risk.memory import *
def gate(u,pend,lag,mode,levels):
    x,v,h,w=init(u,pend,mode=='fast')
    live=np.ones_like(h)
    loss=bill=oldv=oldw=0.
    for j in range(16):
        c=(.01+.09*u[j+4])*(2 if mode=='expensive' else 1.)
        lo,hi=(.06,.16) if pend else (.02,.04)
        idx=(abs(h)>=lo).astype(int)+(abs(h)>=hi).astype(int)
        buy=(levels[j,idx]>c)*live
        bill=bill+buy*c
        cv,cw=buy*v,buy*w
        usedv,usedw=(oldv,oldw) if lag else (cv,cw)
        oldv,oldw=cv,cw
        if pend:
            h,w,cost=physics.pendulum(h,w,-6*h-2*usedw,np)
            loss=loss+cost
        else:
            act=(h+.22*usedw+.015*x+.025*usedv>0).astype(float)
            x,v,h,w=physics.cart(x,v,h,w,act,np)
            loss=loss+live*(8*h*h+.02*w*w+.02*x*x)+(1-live)
            live=live*((abs(x)<=2.4)&(abs(h)<=.20943951023931953))
            x,v,h,w=[z*live for z in (x,v,h,w)]
    return np.stack([-loss-bill,bill,loss])
def check(g,levels,pend,lag):
    old=g['uni']
    inputs=[]
    def record(n):
        v=old(n)
        inputs.append(v[0,:,0].cpu().numpy().astype(float))
        return v
    g['uni']=record
    lv=t.tensor(levels,device='cuda').expand(240,-1,-1)
    y,c=r['a']['simulate'](g,lv,289000000,'nominal',1000)
    g['uni']=old
    u=np.stack(inputs[:4]+inputs[4::2])
    ref=gate(u,pend,lag,'nominal',levels)
    np.testing.assert_allclose(c[0,:,0].cpu().numpy(),ref[1],atol=1e-6)
    np.testing.assert_allclose(y[0,:,0].cpu().numpy(),ref[0],atol=5e-5,rtol=1e-5)
def study():
    for i,k in enumerate(['pendulum','cart']):
        for lag in [0,1]:
            g=r['m']['setup'](k,289000000,lag)
            out=[]
            for j in range(60):
                if j%30==0:
                    z=np.load(f'risk/latency/{k}{lag}{j//30}.npz')
                    val=z['data'][0,:2].astype(float)
                    pick=(val[...,0]+.5*val[...,1]).argmax(0)
                    levels=z['levels'][pick*30+np.arange(30)]
                    check(g,levels[0],i==0,lag)
                cases=[]
                for h,mode in enumerate(['nominal','expensive','fast']):
                    rng=np.random.default_rng(289910000+i*1000000+lag*200000+h*10000+j)
                    u=rng.random((20,2000))
                    x=gate(u,i==0,lag,mode,levels[j%30])
                    rec=[score(x)]
                    for mem,err in [(True,None),(True,rng.normal(0,.001,(16,2,2000))),(False,None)]:
                        y=run(u,i==0,lag,mode,1.,mem,err)[0]
                        rec.append(score(y))
                    cases.append(rec)
                out.append(cases)
            np.savez_compressed(f'risk/observer/{k}{lag}.npz',data=np.stack(out))
            print(k,lag,flush=True)
if __name__=='__main__':
    r['m']['m']['lock']('risk/observer',['risk/observer.md','risk/observer.py','risk/memory/review.md','risk/memory.py','risk/gravity.py','risk/latency.py','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    study()
