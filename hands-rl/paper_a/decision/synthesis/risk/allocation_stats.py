from pathlib import Path
import numpy as np,hashlib,csv,json
from scipy.stats import t,norm
from allocate import names,budget
q=Path('allocation')
for key,digest in json.loads((q/'lock.json').read_text()).items():
    p=Path(key)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==digest
def score(y,s):
    r=y[...,0]-s*y[...,1]
    return np.stack([r.mean(-1),np.sort(r,axis=-1)[...,:r.shape[-1]//10].mean(-1)],-1)
def check_budget(x,p,alloc):
    K=len(p)
    np.testing.assert_array_equal(alloc,budget(x[:,:,:20],p))
    assert np.all(alloc[:5].sum(-1)==40*K) and (alloc[1]==40).all()
    assert np.isin(alloc,[20,30,40,50,60]).all()
    pilot=x[:,:,:20]
    r=pilot[...,0]-1.5*pilot[...,1]
    g=0
    for s in (1,2):
        a=pilot[...,0]-s*pilot[...,1]
        g+=5*np.minimum(a-np.partition(a,1,axis=-1)[...,1,None],0)
    u=(score(pilot,1)+score(pilot,2)).sum(-1)/2
    gap=abs(u[:,1]-u[:,0])
    for arm,vals in [(0,r+g),(2,r+g),(4,r)]:
        sd=(vals[:,1]-vals[:,0]).std(-1,ddof=1)
        ns=np.arange(20,61,10)
        if arm==2:reward=-sd[:,None]**2/ns
        else:
            se=sd[:,None]*np.sqrt(.05-1/ns)
            z=gap[:,None]/np.maximum(se,1e-16)
            reward=se*norm.pdf(z)-gap[:,None]*norm.sf(z)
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
tests=[['task','algorithm','endpoint','estimate','lo','hi','wins']]
rows=[['task','algorithm','motor','block','k','method','n','choose','mean_change','tail_change','regret','stress_regret']]
for i,task in enumerate(['hopper','walker','ant']):
    for j,alg in enumerate(['ppo','sac','td3']):
        z=np.load(q/(task+'_'+alg+'.npz'))
        seed=112800000+100000*i+10000*j
        assert seed==z['seed']
        bank,p,n,act,y=[z[k] for k in ['bank','pairs','n','act','test']]
        assert bank.shape==(4,3,len(p),2,60,3) and y.shape==(3,len(p),2,300,3)
        check_stream(y,i,seed+10,p)
        for b in range(4):
            check_stream(bank[b],i,seed+b,p)
            for m in range(3):
                check_budget(bank[b,m],p,n[b,m])
                for count in np.unique(n[b,m]):
                    x=bank[b,m,:,:,:count]
                    gap=(score(x,1)+score(x,2)).sum(-1)
                    expected=np.broadcast_to(gap[:,1]>gap[:,0],act[b,m].shape)
                    mask=n[b,m]==count
                    np.testing.assert_array_equal(expected[mask],act[b,m][mask])
        u=(score(y,1)+score(y,2))/2
        gap=u[:,:,1]-u[:,:,0]
        triple=score(y,3).sum(-1)
        delta=(act-act[:,:,1:2])[...,None]*gap[None,:,None]
        d=delta[:,:,0].mean((0,2))
        print(task,alg,d.mean(0).round(6),np.count_nonzero(act[:,:,0]!=act[:,:,1]))
        for name,x in zip(['mean','lower10'],d.T):
            w=t.ppf(1-.025/18,2)*x.std(ddof=1)/np.sqrt(3)
            tests.append([task,alg,name,x.mean(),x.mean()-w,x.mean()+w,int(sum(x>0))])
        for b,m,h,k in np.ndindex(act.shape):
            a=act[b,m,h,k]
            v=u[m,k].sum(-1)
            w=triple[m,k]
            rows.append([task,alg,38100+m,b,int(p[k,0]),names[h],n[b,m,h,k],a,*delta[b,m,h,k],v.max()-v[a],w.max()-w[a]])
for f,data in [('pairs',rows),('tests',tests)]:
    with (q/(f+'.csv')).open('w',newline='') as stream:csv.writer(stream,lineterminator='\n').writerows(data)
print('bounds',sum(r[4]>0 for r in tests[1:]),sum(r[5]<0 for r in tests[1:]))
for h in names:
    a=np.array([r[6:] for r in rows[1:] if r[5]==h])
    print(h,a[:,2:].mean(0).round(6),np.count_nonzero(a[:,4]),sum(a[:,2:4].sum(-1)>0),sum(a[:,2:4].sum(-1)<0))
