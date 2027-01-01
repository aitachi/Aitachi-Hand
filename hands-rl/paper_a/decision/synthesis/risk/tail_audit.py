import numpy as np
from scipy.stats import norm
from allocate import budget

def score(y,s):
    r=y[...,0]-s*y[...,1]
    return np.stack([r.mean(-1),np.sort(r,axis=-1)[...,:r.shape[-1]//10].mean(-1)],-1)
def deleted(pilot):
    # Explicitly remove each path from both schedules, taking 1.9 observations in the tail.
    vals=[]
    for l in range(20):
        y=np.delete(pilot,l,axis=2)
        a=0.
        for s in (1,2):
            r=y[...,0]-s*y[...,1]
            u=np.sort(r,axis=-1)
            a+=.5*(r.mean(-1)+(u[...,0]+.9*u[...,1])/1.9)
        vals.append(a[:,1]-a[:,0])
    return 19*np.std(vals,axis=0,ddof=1)

def check_budget(x,p,alloc,stats):

    K=len(p)
    np.testing.assert_array_equal(alloc[1:4],budget(x[:,:,:20],p)[[1,2,0]])
    assert np.all(alloc.sum(-1)==40*K) and (alloc[1]==40).all()
    assert np.isin(alloc,[20,30,40,50,60]).all()
    pilot=x[:,:,:20]
    r=pilot[...,0]-1.5*pilot[...,1]
    g=0
    for s in (1,2):
        a=pilot[...,0]-s*pilot[...,1]
        g+=5*np.minimum(a-np.partition(a,1,axis=-1)[...,1,None],0)
    u=(score(pilot,1)+score(pilot,2)).sum(-1)/2
    gap=abs(u[:,1]-u[:,0])
    h=((r+g)[:,1]-(r+g)[:,0]).std(-1,ddof=1)
    j=deleted(pilot)
    np.testing.assert_allclose(stats,np.column_stack([u[:,1]-u[:,0],h,j]),atol=1e-10)
    assert alloc[[0,5]].min()>=30
    for arm,sd in [(0,j),(2,h),(3,h),(4,j),(5,h)]:
        ns=np.arange(20,61,10)
        if arm==2:reward=-sd[:,None]**2/ns
        else:
            se=sd[:,None]*np.sqrt(.05-1/ns)
            z=gap[:,None]/np.maximum(se,1e-16)
            reward=se*norm.pdf(z)-gap[:,None]*norm.sf(z)
        if arm in (0,5):reward[:,0]=-np.inf
        # Check objective by a separate max-plus convolution in reverse order.
        d=np.array([0.])
        for row in reward[::-1]:
            d=np.max([np.pad(d+a,(m,4-m),constant_values=-np.inf) for m,a in enumerate(row)],0)
        achieved=reward[np.arange(K),(alloc[arm]-20)//10].sum()
        np.testing.assert_allclose(d[2*K],achieved,atol=1e-10)
def check_stream(y,idx,seed,p):
    np.testing.assert_array_equal(y[:,:,0,:,1:],y[:,:,1,:,1:])
    n=y.shape[-2]
    rng=np.random.default_rng(seed)
    nq,nv=[(6,6),(9,9),(15,14)][idx]
    rng.random((3*n,nq))
    if idx==2:rng.normal(size=(3*n,nv))
    else:rng.random((3*n,nv))
    price=rng.uniform(.01,.18,(16,3,n)).astype('f')
    coin=rng.random((16,3,n)).astype('f')
    high=(p[None,:,4].astype(int)>>np.arange(16)[:,None])&1
    buy=coin[:,:,None,:]<(.1+.8*high.astype('f'))[:,None,:,None]
    np.testing.assert_array_equal(buy.sum(0),y[:,:,0,:,2])
    np.testing.assert_allclose((price[:,:,None,:]*buy).sum(0,dtype=float),y[:,:,0,:,1],atol=1e-10)
