"""A168.5. Use the same physical transitions and reward functions as A168.3."""
from repeat import *
def setup(task,seed):
    g=model(task,seed)
    g['pi']=g['Net'](7)
    g['pi'].load_state_dict(t.load('r4/'+task+'.pt',weights_only=True))
    return g
def phi(x,pend):
    h=(x[:,:,3:4]*(2 if pend else 6)).clamp_max(3)
    z=x[:,:,1:2].clamp_max(3)
    a=t.ones_like(h)
    return t.cat((a,h,h*h,z,h*z),2)
def learn(g,seed):
    dim=5
    beta=t.zeros(240,16,dim,1,device='cuda')
    eps=g['arms']([.15,.30]*4)
    cond=g['arms']([0.,0.,1.,1.]*2)
    view=t.cat((t.ones_like(cond),cond.expand(-1,1,4)),2)
    def rule(x):
        f=phi(x,g['pend'])*view
        j=len(history)
        history.append(f)
        pred=(f@beta[:,j])
        return eps+(1-2*eps)*(pred>x[:,:,5:6]).float()
    trace=[]
    for i in range(147):
        history=[]
        t.manual_seed(seed+i)
        batch,y,c=g['rollout'](256,'train',rule)
        state,act,reward,_=[t.stack(b,1) for b in zip(*batch)]
        d=g['receipt'].reshape(240,16,256,1)
        live=g['alive'].reshape_as(d)
        p=(1+act)*.5
        loss=(-reward).flip(1).cumsum(1).flip(1)-d*state[:,:,:,5:6]
        other=loss.reshape(240,16,2,128,1).mean(3,True).flip(2).expand(-1,-1,-1,128,-1).reshape_as(d)
        # Center by the other half-batch. Decisions are drawn before updates.
        moment=(p-d)*(loss-other)/(p*(1-p))
        f=t.stack(history,1)
        ft=(f*live).transpose(2,3)
        estimate=t.linalg.solve(ft@f+3*t.eye(dim,device='cuda'),ft@moment)
        beta.lerp_(estimate,1./min(24,i+1))
        if i%20==0 or i==146:trace.append(g['stats'](y,c).cpu().numpy())
    return beta,np.stack(trace)
def evaluate_all(g,beta,seed):
    stages=[]
    def policy(x):
        j=len(stages);stages.append(j)
        return (phi(x,g['pend'])@beta[:,j]>x[:,:,5:6]).float()
    early=lambda x:(x[:,:,6:7]>g['arms']([.75,.5]*4)).float()
    cheap=lambda x:(x[:,:,5:6]<=g['arms']([.035,.065]*4)).float()
    result=[]
    for j,k in enumerate(['valid']+settings+['triple']):
        stages.clear()
        v=[]
        for fn,idx in [(policy,slice(0,4)),(early,slice(0,2)),(cheap,slice(0,2)),('net',slice(2,4))]:
            v.append(evaluate(g,k,fn,seed+2000000+j,2000)[idx])
        result.append(np.concatenate(v))
    return np.stack(result)
def setup_triple(task,seed):
    g=setup(task,seed)
    # Only replace the price multiplier in the sensor simulator.
    src=source[source.index('S = cfg.get'):source.index('for ai, alg')]
    src=alter(src)
    part=src[src.index('@t.no_grad()\ndef rollout'):src.index('def mean(z)')]
    assert "2 if task=='expensive' else 1." in part
    exec(part.replace("2 if task=='expensive' else 1.","2 if task=='expensive' else (3 if task=='triple' else 1.)"),g)
    return g
if __name__=='__main__':
    assert Path('r4/review.md').exists()
    lock('r5',['engine.py','sensor.py','physics.py','repeat.py','threshold.py','plan5.md','r4/review.md','r4/lock.json'])
    for i,k in enumerate(families):
        seed=15010000+i*100000
        g=setup_triple(k,seed)
        t.cuda.synchronize();now=time.time()
        b,trace=learn(g,seed)
        assert t.equal(b[:120],b[120:])
        t.save(b[:120].clone(),'r5/'+k+'.pt')
        t.cuda.synchronize()
        print(k,'seconds',time.time()-now,flush=True)
        z=evaluate_all(g,b,seed)
        assert np.isfinite(z).all()
        np.savez('r5/'+k+'.npz',trace=trace[:,:120],data=z)
        del g
