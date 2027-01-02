"""Post-training checks. Run from synthesis with CUDA."""
import sys
sys.path.insert(0,'risk')
from branch_audit import check
from angle import *
def audit(g,z,seed):
    for key in ['levels','extra']:
        levels=t.tensor(z[key],device=D)
        assert levels.min()>=0 and levels.max()<=.60001
        x=evaluate(g,levels,seed)
        if key=='levels':np.testing.assert_allclose(x,z['data'][:,:8],atol=2e-6)
        else:np.testing.assert_allclose(x[:,:4],z['data'][:,8:12],atol=2e-6)
        a,b,w,idx,y,cost=pair(g,levels,seed+70000,audit=True)
        eta=t.quantile(y.flatten(1),.9,dim=1)[:,None,None]
        prices=t.linspace(0,.6,121,device=D)
        v=conditional(a,b,w,idx,eta,t.full_like(eta,.25),prices,t.full_like(eta,2.),t.zeros_like(eta,dtype=t.bool))
        assert v.diff(dim=3).max()<2e-5
        for i in [0,21,120]:
            def u(x):return .75*x+2.5*(x-eta).relu()
            d=w*(u(a)-u(b+prices[i]))
            for h in range(3):
                manual=(d*(idx==h)).mean(2)+.25*d.mean(2)
                t.testing.assert_close(v[:,:,h,i],manual,rtol=2e-5,atol=2e-5)
    for i,n in enumerate([8,16]):
        scores=z['grid'+str(n)].astype(float)
        np.testing.assert_array_equal(z['picks'][i],(scores[...,0]+np.array([0.,.5])[:,None,None]*scores[...,1]).argmax(1))
    grid=m['deploy'](g,seed,levels[:,:,:1],z['picks'])
    np.testing.assert_allclose(grid[:,[12,13,8,9]],z['data'][:,12:],atol=2e-6)
if __name__=='__main__':
    check('angle')
    for j,k in enumerate(m['families']):
        seed=193910000+j*100000
        g=m['setup'](k,seed,1)
        audit(g,np.load('risk/angle/'+k+'.npz'),seed)
        print('passed',k)
