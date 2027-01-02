"""Check both deployments and the original one-step latency against the rebuilt simulator."""
import sys
sys.path.insert(0,'risk')
from branch_audit import check
from latency import *
check('latency')
for path in sorted(Path('risk/latency').glob('*.npz')):
    k=path.stem[:-2]
    lag=int(path.stem[-2])
    z=np.load(path)
    seed=int(z['seed'])
    levels=t.tensor(z['levels'],device='cuda')
    now=setup(k,seed,0)
    stale=setup(k,seed,1)
    for g,h in [(now,0),(stale,1)]:
        a['pair'](g,levels,seed+70000,audit=True)
        d=test(g,seed,levels,z['picks'])
        np.testing.assert_allclose(d,z['data' if lag==h else 'transfer'],rtol=1e-5,atol=2e-6)
    ref=a['simulate'](now,levels,seed+70001,'late',256)
    new=a['simulate'](stale,levels,seed+70001,'nominal',256)
    for u,v in zip(ref,new):assert t.equal(u,v)
    if lag:assert levels[:,:,-1].isfinite().all()
    print(path.stem,'passed',flush=True)
