"""Independent fixed-grid check on the original two paid-velocity systems."""
from support import *
D = 'cuda'
def setup(k,seed,broad):
    g=environment(k,seed,broad)
    src=source[source.index("S = cfg.get"):source.index("for ai, alg")]
    part=alter(src)
    part=part[part.index('@t.no_grad()\ndef rollout'):part.index('def mean(z)')]
    if broad:part=part.replace('.09*uni(n)','(.19 if task=="train" else .09)*uni(n)')
    part=part.replace("2 if task=='expensive' else 1.","2 if task=='expensive' else (3 if task=='triple' else 1.)")
    part=part.replace('ds=[];ms=[]','ds=[];ms=[];oldv=vel*0;oldcart=v*0;grant=v*0').replace('        if pend:\n            torque','''        rv=grant*oldv if task=='late' else d*vel
        cv=grant*oldcart if task=='late' else d*v
        oldv=vel;oldcart=v;grant=d
        if pend:
            torque''').replace('2*d*vel','2*rv').replace('.22*d*vel','.22*rv').replace('.025*d*v','.025*cv')
    assert 'oldcart' in part and '2*rv' in part
    exec(part,g)
    return g

def fit(g,seed):
    """IPW gradient score using pre-batch quantile, common price-independent threshold."""
    lam=g['arms']([0.,0.,.1,.1,.25,.25,.5,.5])
    eps=g['arms']([.15,.3]*4)
    level=t.zeros(240,16,1,device=D)
    eta=t.ones((240,1,1),device=D)
    trace=[]
    for i in range(147):
        t.manual_seed(seed+i)
        js=[]
        def rule(x):
            j=len(js);js.append(j)
            return eps+(1-2*eps)*(level[:,j:j+1] > x[:,:,5:6]).float()
        batch,ret,bill=g['rollout'](256,'train',rule)
        x,a,r,_=[t.stack(arr,1) for arr in zip(*batch)]
        p=(1+a[:,:,:,0])*.5
        d=g['receipt'].reshape_as(p)
        live=g['alive'].reshape_as(d)
        fee=d*x[:,:,:,5]
        l=-ret.transpose(1,2)-fee
        future=(-r[:,:,:,0]).flip(1).cumsum(1).flip(1)-fee
        def center(y):
            return y-y.reshape(240,16,2,128).mean(3,True).flip(2).expand(-1,-1,-1,128).reshape_as(y)
        ratio=live*(p-d)/(p*(1-p))
        den=live.sum(2,True)+3
        # Subtract a history-only hinge term as a control variate.
        past=l-future
        tail=10*((l-eta).relu()-(past-eta).relu())
        value=(ratio*((1-lam)*center(future)+lam*center(tail))).sum(2,True)/den
        # Invert the monotone fee curve by bisection.
        bound=t.full_like(level,.6)
        low=t.zeros_like(level)
        weight=live*(d/p)*10
        for _ in range(9):
            c=(bound+low)/2
            inc=weight*((l+c-eta).relu()-(l-eta).relu())
            above=(1-lam)*c+lam*inc.sum(2,True)/den>=value
            bound=t.where(above,c,bound)
            low=t.where(above,low,c)
        target=t.where(value<=0,0.,(bound+low)/2)
        level.lerp_(target,1/min(i+1,24))
        eta.lerp_(t.quantile(-ret,.90,dim=1,keepdim=True),1/min(i+1,10))
        if i%20==0 or i==146:trace.append(g['stats'](ret,bill).cpu().numpy())
    return level,np.stack(trace)

def search_controls(g,seed):
    results=[]
    for per in [8,16]:
        scores=[]
        for j in range(16):
            for start in range(0,per,8):
                def rule(x):
                    caps=g['arms']([.20*i/per for i in range(1+start,9+start)])
                    return ((x[:,:,6:7]>(15-j)/16)&(x[:,:,5:6]<=caps)).float()
                scores.append([evaluate(g,'train',rule,seed+q,2352//per) for q in (30000,40000)])
        a=np.array(scores).transpose(1,0,2,3,4).reshape(2,16*per,30,3)
        pick=(a[...,0]+np.array([0.,.5])[:,None,None]*a[...,1]).argmax(1)
        results.append((a,pick))
    return results

def deploy(g,seed,levels,chosen):
    scores=[]
    for j,k in enumerate(['valid','nominal','expensive','fast','triple','late']):
        js=[]
        def net(x):
            i=len(js);js.append(i)
            return (levels[:,i:i+1]>x[:,:,5:6]).float()
        v=[evaluate(g,k,net,seed+2000000+j,2000)]
        for per,pick in zip([8,16],chosen):
            step=t.tensor(pick//per+1,device=D).reshape(60,1,1).repeat(4,1,1)
            price=t.tensor(.2*(pick%per+1)/per,device=D,dtype=t.float32).reshape(60,1,1).repeat(4,1,1)
            for extend in [False,True]:
                cap=t.where(price>=.2,1.,price) if extend else price
                fn=lambda x:((x[:,:,6:7]>1-step/16)&(x[:,:,5:6]<=cap)).float()
                v.append(evaluate(g,k,fn,seed+2000000+j,2000)[:2])
        scores.append(np.concatenate(v))
    return np.stack(scores)

if __name__=='__main__':
    assert Path('risk/review.md').exists()
    lock('risk/pricing',['risk/second.md','risk/pricing.py','risk/review.md','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py'])
    for i,k in enumerate(families):
        seed=39100000+i*100000
        for b in [0,1]:
            g=setup(k,seed,b)
            levels,trace=fit(g,seed)
            fits=search_controls(g,seed)
            data=deploy(g,seed,levels,[p for a,p in fits])
            assert np.isfinite(data).all()
            assert np.allclose(data[:4,8:10],data[:4,10:12])
            assert np.allclose(data[:4,12:14],data[:4,14:])
            np.savez_compressed('risk/pricing/'+k+str(b)+'.npz',data=data,levels=levels.cpu().numpy(),trace=trace,grid8=fits[0][0],grid16=fits[1][0],picks=np.stack([p for a,p in fits]))
            print(k,b,flush=True)
            del g
