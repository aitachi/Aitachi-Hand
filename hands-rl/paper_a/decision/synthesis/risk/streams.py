"""Reject repeated collections, check nested implementations against the training ledgers. Run from synthesis."""
import numpy as np,torch as t,runpy
a=runpy.run_path('risk/angle.py')
b=runpy.run_path('risk/branch.py')
for j,k in enumerate(a['m']['families']):
    invalid=np.load('risk/angle_invalid/'+k+'.npz')
    assert np.count_nonzero(invalid['trace'][-2,:,1]==invalid['trace'][-1,:,1])>0
    for study in ['branch','angle']:
        z=np.load('risk/'+study+'/'+k+'.npz')
        assert np.unique(z['trace'][:,0,1]).size==len(z['trace'])
        if study=='branch':continue
        assert all(len(np.unique(v,axis=0))==147 for v in z['training_checks'])
        seed=204910000+100000*j
        g=a['m']['setup'](k,seed,1)
        levels=t.tensor(z['levels'],device='cuda')
        for i in (0,37,102):
            u=b['branches'](g,levels[:,:,:1],seed+i)
            v=a['pair'](g,levels[:,:,:1].expand(-1,-1,3),seed+i,audit=True)
            for x,y in zip(u,[v[l] for l in [0,1,2,4,5]]):assert t.equal(x,y)
            eta=t.ones(240,1,1,device='cuda')
            p=t.linspace(0,.6,121,device='cuda')
            h=a['conditional'](*v[:4],eta,.25*eta,p,eta*0,eta.bool())
            r=b['gain'](*u[:3],eta,.25*eta,p)
            t.testing.assert_close(h[:,:,0],r,rtol=2e-5,atol=2e-5)
        print(k,'repeated run caught, fresh streams and nested implementation verified')
