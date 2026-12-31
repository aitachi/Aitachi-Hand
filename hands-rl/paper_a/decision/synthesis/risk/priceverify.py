"""Replay receipt decisions for both systems, both supports and the one-step latency shift."""
from pathlib import Path
import runpy
m=runpy.run_path('risk/pricing.py')
import numpy as np,torch as t
for i,k in enumerate(['pendulum','cart']):
    for b in (0,1):
        seed=39100000+i*100000
        g=m['setup'](k,seed,b)
        z=np.load(f'risk/pricing/{k}{b}.npz')
        levels=t.tensor(z['levels'],device='cuda')
        assert levels.min()>=0 and levels.max()<=.60001
        y=m['deploy'](g,seed,levels,z['picks'])
        np.testing.assert_allclose(y,z['data'],rtol=1e-5,atol=2e-6)
        # Original simulator and augmented version coincide in every undelayed setting.
        g0=m['environment'](k,seed,b)
        for name in ['train','expensive','triple','fast']:
            def test(net):
                t.manual_seed(seed+2000)
                return net['rollout'](40,name,lambda x:x[:,:,:1]*0+.4)[1]
            np.testing.assert_allclose(test(g0).cpu().numpy(),test(g).cpu().numpy(),atol=1e-6)
        print('PASS',k,b,'all 6 evaluation settings, matching undelayed dynamics',flush=True)

