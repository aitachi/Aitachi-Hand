"""Run from synthesis using CUDA environment. Independent paired Monte Carlo, no policy search."""
from risk.memory import *
from scipy.stats import t as student
dest=Path('risk/innovation')
def simulate(u,epsilon,pend,lag,refresh):
    x,v,h,w=init(u,pend,False)
    live=np.ones_like(h)
    loss=bill=oldv=oldw=0.
    errors=[]
    for j in range(16):
        if j:
            w=w+epsilon[j-1]
            vc,wc=recover(pend,1.,x,h,oldx,oldh,act)
            errors.append(np.max(abs((w-wc-epsilon[j-1])*live)))
            if not pend:errors.append(np.max(abs((v-vc)*live)))
        paid=j==0 or (refresh and j+lag<16)
        if paid:
            vc,wc=v,w
            bill=bill+live*(.01+.09*u[4+j])
        oldx,oldh=x,h
        usedv,usedw=(oldv,oldw) if lag else (vc,wc)
        oldv,oldw=vc,wc
        if pend:
            act=np.clip(-6*h-2*usedw,-2,2)
            h,w,cost=physics.pendulum(h,w,act,np)
            loss=loss+cost
        else:
            act=(h+.22*usedw+.015*x+.025*usedv>0).astype(float)
            x,v,h,w=physics.cart(x,v,h,w,act,np)
            loss=loss+live*(8*h*h+.02*w*w+.02*x*x)+(1-live)
            live=live*((abs(x)<=2.4)&(abs(h)<=.20943951023931953))
            x,v,h,w=[z*live for z in (x,v,h,w)]
    assert max(errors)<1e-10
    return np.stack([-loss-bill,bill,loss]),max(errors)
def study():
    out=[['task','delay','sigma','endpoint','change','lo','hi','mean_bill_change','mean_loss_change','max_residual_error']]
    records=[]
    for i,task in enumerate(['pendulum','cart']):
        for lag in [0,1]:
            for j,sigma in enumerate([0.,.1,.3,.6,1.2]):
                seed=301910000+i*1000000+lag*200000+j*10000
                def generate(b):
                    rng=np.random.default_rng(seed+b)
                    return rng.random((20,1000)),rng.normal(0,sigma,(15,1000))
                u,epsilon=[np.concatenate(z,axis=1) for z in zip(*(generate(b) for b in range(30)))]
                a,e0=simulate(u,epsilon,i==0,lag,0)
                b,e1=simulate(u,epsilon,i==0,lag,1)
                if j==0:np.testing.assert_allclose(a[2],b[2],atol=1e-10,rtol=0)
                z=np.array([[score(v) for v in np.split(y,30,axis=1)] for y in [a,b]])
                records.append(z)
                d=z[1]-z[0]
                np.testing.assert_allclose(d[:,0]+d[:,2]+d[:,3],0,atol=1e-10)
                for n,key in enumerate(['mean','tail']):
                    r=d[:,n]
                    h=student.ppf(1-.025/40,29)*r.std(ddof=1)/np.sqrt(30)
                    out.append([task,lag,sigma,key,r.mean(),r.mean()-h,r.mean()+h,*d[:,2:].mean(0),max(e0,e1)])
                print(task,lag,sigma,np.round(d[:,:2].mean(0),4),flush=True)
    np.savez_compressed(dest/'blocks.npz',scores=np.stack(records))
    with (dest/'tests.csv').open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(out)
if __name__=='__main__':
    r['m']['m']['lock']('risk/innovation',['risk/innovation.md','risk/innovation.py','risk/observer/review.md','risk/memory.py','physics.py'])
    study()
