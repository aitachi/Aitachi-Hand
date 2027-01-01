"""Alternative stage ranking and one-slot queue, sharing motor and physics code."""
import deadline as base
from world import *
z=np.load(base.table)
c=np.arange(10,181)/1000
a=z['charge'].mean(0)
score=(z['tail']+z['neutral']).mean(0)-c.mean()-np.array([np.interp(c,np.arange(55)/100,y).mean() for y in a])
order=np.argsort(-score[:15])
for b in range(4):
    x=np.load(f'volume/b{b}.npz')
    e=base.agent(b)
    for s in [1,2,3]:
        e.start(500,int(x['seed'])+10+s)
        cost=e.p.cpu().numpy()[...,0]*s
        coins=e.coin.cpu().numpy()[...,0]
        active=np.arange(16)[:,None,None]<x['p'][:,0][None,:,None]
        d=coins<np.where(active,.9,.1)
        bill=(cost*d).sum(0,dtype=float)
        deliveries=d.copy()
        deliveries[order]=d[:15]
        total=-bill
        for j in range(16):
            e.obs(j,s)
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=prev
            prev=now
            r,mask=e.transition(j,gpu(deliveries[j-1,:,:,None]) if j else 0.)
            total+=(r.double()+mask*e.price).cpu().numpy()[:,:,0]
        np.testing.assert_allclose(x['test'][s-1,:,0,:,0],total,atol=2e-6,rtol=0)
    e.close()
    print('PASS',b)
