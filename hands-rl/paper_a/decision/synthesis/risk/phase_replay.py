"""Check unshifted ordering separately with a queue of stored velocity readings."""
from world import *
for path in sorted(Path('phase').glob('*.npz')):
    task,alg=path.stem.split('_')
    e=World(task,alg)
    z=np.load(Path('data')/path.name)
    test=np.load(path)
    for lag in (0,1):
        e.start(400,int(test['seed'])+1)
        out=np.zeros((3,400,3),dtype='f')
        prev=None
        for j in range(H):
            e.obs(j)
            price=e.price.cpu().numpy()[...,0]
            cost=np.stack([np.interp(price[k],np.arange(55)/100,z['charge'][k,j]) for k in range(3)])
            take=price+cost<(z['tail']+z['neutral'])[:,j,None]
            order=(e.coin[j].cpu().numpy()[...,0]<np.where(take,.9,.1))
            record=(e.o[:,:,e.k:].clone(),gpu(order[...,None]))
            if lag and prev is not None:e.o[:,:,e.k:]=prev[0]
            mask=record[1] if not lag else (prev[1] if prev else 0.)
            prev=record
            utility,_=e.transition(j,mask)
            raw=utility+mask*e.price
            out[...,0]+=raw.cpu().numpy()[...,0]-price*order
            out[...,1]+=price*order
            out[...,2]+=order
        np.testing.assert_allclose(out,test['y'][lag,0,:,0],rtol=0,atol=5e-6)
    e.close()
    print(path.stem,'nominal orders and delay queue agree')
