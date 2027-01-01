"""Direct triple-price rollouts of the selected risk policies, reusing world physics."""
from world import *
for k in TASKS:
    for a in ALGS:
        z=np.load('canonical/'+k+'_'+a+'.npz')
        e=World(k,a)
        e.start(500,int(z['seed'])+1)
        x=np.zeros((3,500))
        for j in range(16):
            e.obs(j,3)
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=prev
            prev=now
            high=(z['sel'][:,0]//(2**j))%2
            order=(e.coin[j]<gpu(np.where(high,.9,.1))[:,None,None]).float()
            r,d=e.transition(j,grant if j else 0.)
            x+=(r.double()+d*e.price-order*e.price).cpu().numpy()[:,:,0]
            grant=order
        e.close()
        y=z['test'][:,0]
        err=np.abs(x-y[:,:,0]+3*y[:,:,1]).max()
        print(k,a,err)
        assert err<3e-6
