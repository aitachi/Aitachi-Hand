"""Independently reconstruct the selected schedule with a stored velocity queue."""
from deadline import *
from torch.nn.functional import linear
z=np.load(table)
gain=z['neutral'].mean(0)+z['tail'].mean(0)
charge=z['charge'].mean(0)
for b in range(4):
    test=np.load(q/f'b{b}.npz')
    e=World('hopper','ppo')
    def make(w):
        def act(x,d,k):
            x=((x-gpu(w['mean']))/(gpu(w['var'])+1e-8).sqrt()).clamp(-10,10)
            x[:,:,k:]*=d
            for key in ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']:
                x=linear(x,gpu(w[key+'.weight']),gpu(w[key+'.bias']))
                if key!='action_net':x=x.tanh()
            return x.clamp(-1,1)
        return act
    fs=[make(dict(np.load(p))) for p in motors[3*b:3*b+3]]
    original=agent(b)
    e.start(500,int(test['seed'])+1)
    e.obs(0)
    mask=t.ones((3,500,1),device=D)
    probe=t.cat([f(e.o[i:i+1],mask[i:i+1],e.k) for i,f in enumerate(fs)])
    t.testing.assert_close(probe,original.act(e.o,mask,e.k),atol=2e-5,rtol=1e-5)
    e.act=original.act
    for s in (1,2,3):
        e.start(500,int(test['seed'])+s)
        grant=t.zeros_like(mask)
        out=np.zeros((3,500,3))
        for j in range(16):
            e.obs(j,s)
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=prev
            prev=now
            r,d=e.transition(j,grant)
            c=e.price.cpu().numpy()[:,:,0]
            h=(j-test['picks'][:,0])%16
            limit=np.stack([np.interp(c[i],np.arange(55)/100,charge[k]) for i,k in enumerate(h)])
            order=e.coin[j,:,:,0].cpu().numpy()<np.where((gain[h,None]>c+limit)&(j<15),.9,.1)
            out[...,0]+=(r.double()+d*e.price).cpu().numpy()[:,:,0]-order*c
            out[...,1]+=order*c
            out[...,2]+=order
            grant=gpu(order[...,None])
        np.testing.assert_allclose(test['y'][s-1,:,0,:,:3],out,rtol=0,atol=1e-8)
    e.close()
    original.close()
    print('PASS',b)
