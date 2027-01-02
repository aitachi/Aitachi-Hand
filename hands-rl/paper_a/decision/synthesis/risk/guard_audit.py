import sys
sys.path.insert(0,'risk')
from branch_audit import check
from guard import *
from pathlib import Path
check('guard')
for f in sorted(Path('risk/guard').glob('*.npz')):
    z=np.load(f)
    seed=int(z['seed'])
    k=f.stem[:-2]
    lag=int(f.stem[-2])
    levels=t.tensor(z['levels'],device=D)
    assert levels.min()>=0 and levels.max()<=.60001
    for key,h in [('data',lag),('transfer',1-lag)]:
        g=m['setup'](k,seed,h)
        a['pair'](g,levels,seed+70000,audit=True)
        np.testing.assert_allclose(a['evaluate'](g,levels,seed),z[key],atol=2e-6)
    print(f.stem,'passed',flush=True)
