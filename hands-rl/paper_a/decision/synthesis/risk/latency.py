"""Independent fit under each known latency. Invoke from synthesis."""
import runpy,inspect,time
import torch as t
import numpy as np
from pathlib import Path
a=runpy.run_path('risk/angle.py')
m=a['m']
def setup(k,seed,lag):
    g=m['setup'](k,seed,1)
    if lag:
        import textwrap
        code=textwrap.dedent(inspect.getsource(m['setup']))
        assert code.count("if task=='late' else")==2
        ns=m.copy()
        exec(code.replace("if task=='late' else","if True else"),ns)
        g=ns['setup'](k,seed,1)
    return g
def test(g,seed,l,picks):
    policy=a['evaluate'](g,l,seed)
    grids=m['deploy'](g,seed,l[:,:,:1],picks)
    np.testing.assert_array_equal(policy[:,2:4],grids[:,2:4])
    return np.concatenate([policy,grids[:,[12,13,8,9]]],1)
def train(k,seed,lag):
    g=setup(k,seed,lag)
    levels,trace,checks=a['optimize'](g,seed)
    fits=m['search_controls'](g,seed)
    picks=np.stack([p for _,p in fits])
    data=test(g,seed,levels,picks)
    other=setup(k,seed,1-lag)
    transfer=test(other,seed,levels,picks)
    # All models agree on a held-out scenario explicitly labeled late.
    np.testing.assert_array_equal(data[-1],transfer[-1])
    return dict(levels=levels.cpu().numpy(),trace=trace,checks=checks,picks=picks,data=data,transfer=transfer,grid8=fits[0][0],grid16=fits[1][0])
if __name__=='__main__':
    files=['risk/latency.md','risk/latency.py','risk/angle/review.md','risk/angle.py','risk/branch.py','risk/pricing.py','engine.py','sensor.py','physics.py','support.py','threshold.py','repeat.py','grid.py']
    m['lock']('risk/latency',files)
    for j,k in enumerate(m['families']):
        for lag in [0,1]:
            for b in range(2):
                seed=215910000+j*1000000+lag*200000+b*50000
                start=time.time()
                out=train(k,seed,lag)
                np.savez_compressed(f'risk/latency/{k}{lag}{b}.npz',seed=seed,**out)
                print(k,lag,b,time.time()-start,flush=True)
