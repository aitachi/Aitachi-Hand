"""Independent order reconstruction and selected boundary replay using world dynamics."""
from world import *
for task in TASKS:
    for alg in ALGS:
        z=np.load(f'exchange/{task}_{alg}.npz')
        e=World(task,alg)
        h=np.argmin(abs(np.log(z['pairs'][:,3])))
        e.start(300,int(z['seed'])+1)
        u,v=z['pairs'][h,1:3].astype(int)
        perm=list(range(16))
        perm[u],perm[v]=v,u
        total=np.zeros((3,300))
        price=e.p.cpu().numpy()[...,0]
        coin=e.coin.cpu().numpy()[...,0]
        mask=int(z['pairs'][h,5])
        for j,i in enumerate(perm):
            e.obs(j)
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=prev
            prev=now
            r,d=e.transition(j,grant if j else 0.)
            buy=coin[i]<(.9 if mask&(1<<j) else .1)
            total+=(r.double()+d*e.price).cpu().numpy()[:,:,0]-price[i]*buy
            grant=gpu(buy[...,None])
        e.close()
        y=z['test'][:,h,1]
        err=abs(total-y[...,0]+y[...,1]).max()
        print(task,alg,h,err)
        assert err<2e-6
