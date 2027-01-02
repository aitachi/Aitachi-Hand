import sys
sys.path.insert(0,'risk')
from branch_audit import check
from domain import *
check('domain')
for block in [0,1]:
    z=np.load(f'risk/domain/b{block}.npz')
    seed=int(z['seed'])
    l,other=[t.tensor(z[key],device=D) for key in ('levels','other')]
    mix=environment(seed,'mix')
    v=a['pair'](mix,l,seed+90000,audit=True)[4]
    q=quantiles(v).cpu().numpy()[:,0]
    vs=v.cpu().numpy().reshape(240,-1,2)
    ref=np.quantile(vs,.9,axis=1)
    ref[60:120]=np.quantile(vs[60:120].reshape(60,-1),.9,axis=1)[:,None]
    np.testing.assert_allclose(q,ref,atol=2e-5)
    for i,f in enumerate([.7,1.3]):
        g=environment(seed,f)
        r0=a['simulate'](g,l,seed+70000,'nominal',128)
        r1=a['simulate'](mix,l,seed+70000,'nominal',128)
        for x,y in zip(r0,r1):t.testing.assert_close(x[:,i::2],y[:,i::2],atol=5e-5,rtol=1e-5)
    np.testing.assert_allclose(evaluate(seed,l,other),z['data'],atol=2e-6)
    for j,f in enumerate([.75,.8,1.,1.2]):
        g=environment(seed,f)
        for i,p in enumerate(['pick','pick_nominal']):
            grid=r['evaluate'](g,l,z[p],seed+2000001+j)[8:]
            np.testing.assert_array_equal(grid,z['data'][j+1,10+2*i:12+2*i])
    print('passed',block,flush=True)
