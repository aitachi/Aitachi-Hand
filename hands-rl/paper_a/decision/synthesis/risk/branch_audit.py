"""Run from synthesis with CUDA."""
from pathlib import Path
import sys,runpy
sys.path.insert(0,'risk')
from branch import *
import json
def check(name):
    for f,h in json.loads(Path('risk/'+name+'/lock.json').read_text()).items():
        import hashlib
        assert hashlib.sha256(Path(f).read_text().encode()).hexdigest()==h
def identity(g,levels,seed):
    a,b,w,f,fee=branches(g,levels,seed)
    js=[]
    def net(x):
        i=len(js);js.append(i)
        return (levels[:,i:i+1]>x[:,:,5:6]).float()
    t.manual_seed(seed)
    _,ret,cost=g['rollout'](128,'train',net)
    t.testing.assert_close(ret.flatten(1),-f.flatten(1),rtol=0,atol=0)
    t.testing.assert_close(cost.flatten(1),fee.flatten(1),rtol=0,atol=0)
    assert (a[w==0]==b[w==0]).all()
    p=t.linspace(0,.6,121,device=D)
    eta=t.quantile(f.flatten(1),.9,dim=1)[:,None,None]
    lam=t.full_like(eta,.25)
    curve=gain(a,b,w,eta,lam,p)
    assert (curve.diff(dim=2)<=1e-6).all()
    for i in [0,17,120]:
        def u(z):return .75*z+2.5*(z-eta).relu()
        err=((u(a)-u(b+p[i]))*w).mean(2)-curve[:,:,i]
        assert err.abs().max()<1e-5
    root=invert(curve,p)
    assert (root>=0).all() and (root<=.60001).all()
    k=((root/.005).floor().long()).clamp_max(119)
    r=curve.gather(2,k).lerp(curve.gather(2,k+1),root/.005-k)
    assert ((r.abs()<2e-5)|(root<1e-6)|(root>.59999)).all()
if __name__=='__main__':
    check('branch')
    for i,k in enumerate(m['families']):
        seed=182910000+i*100000
        g=m['setup'](k,seed,1)
        z=np.load('risk/branch/'+k+'.npz')
        levels=t.tensor(z['levels'],device=D)
        identity(g,levels,seed+60000)
        for key,idx in [('levels',slice(0,8)),('ipw',slice(8,16))]:
            r=m['deploy'](g,seed,t.tensor(z[key],device=D),z['picks'])
            np.testing.assert_allclose(r[:,:8],z['data'][:,idx],atol=2e-6)
            np.testing.assert_allclose(r[:,8:],z['data'][:,16:],atol=2e-6)
        print('paired and evaluation audits passed',k)
