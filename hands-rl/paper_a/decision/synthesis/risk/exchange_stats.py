from pathlib import Path
from scipy.stats import t
import numpy as np,hashlib,json,csv
q=Path('exchange')
for key,digest in json.loads((q/'lock.json').read_text()).items():
    p=Path(key)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==digest
margins={(r['task'],r['algorithm'],int(r['k'])):float(r['critical_weight']) for r in csv.DictReader(open('canonical/margins.csv'))}
rows=[['task','algorithm','motor','k','out','in','boundary','gap','stable','near','source','local','hybrid','calibration_gap','mean_delta','tail_delta','triple_mean_delta','triple_tail_delta']]
tests=[['task','algorithm','endpoint','estimate','lo','hi','wins']]
def score(y,scale):
    r=y[...,0]-scale*y[...,1]
    n=r.shape[-1]//10
    eta=np.partition(r,n-1,axis=-1)[...,n-1]
    tail=eta-10*np.maximum(eta[...,None]-r,0).mean(-1)
    np.testing.assert_allclose(tail,np.sort(r,axis=-1)[...,:n].mean(-1),atol=1e-10)
    return np.stack([r.mean(-1),tail],-1)
tasks=['hopper','walker','ant']
for i,task in enumerate(tasks):
    for j,alg in enumerate(['ppo','sac','td3']):
        z=np.load(q/(task+'_'+alg+'.npz'))
        seed=101700000+i*100000+j*10000
        assert z['seed']==seed
        p=z['pairs']
        codes=np.load('canonical/'+task+'_'+alg+'.npz')['codes']
        assert list(p[:,0])==[h for h in range(1,15) if np.isfinite(margins[task,alg,h])]
        sources=[np.load('data/'+a+'_'+alg+'.npz') for a in tasks if a!=task]
        def both(key):return np.concatenate([s[key] for s in sources]).astype(float)[:,:15]
        c=np.arange(10,181)/1000
        f=np.arange(10,181)%10/10
        lo=np.arange(10,181)//10
        ch=both('charge')
        b=both('neutral')
        d=both('tail')-((1-f)*ch[:,:,lo]+f*ch[:,:,lo+1]).mean(2)
        for row in p:
            k,u,v=row[:3].astype(int)
            np.testing.assert_allclose(row[3],margins[task,alg,k],rtol=1e-8)
            assert row[4]==codes[1,k] and int(row[4])^(1<<u)^(1<<v)==row[5]
            assert int(row[4])&(1<<u) and not int(row[4])&(1<<v)
            gap=(b+d)[:,v]-(b+d)[:,u]
            np.testing.assert_allclose(row[6:],[gap.mean()]+[np.delete(gap,l).mean() for l in range(6)],atol=1e-12)
            np.testing.assert_allclose((b+row[3]*d).mean(0)[[u,v]],(b+row[3]*d).mean(0)[u],atol=1e-10)
        for stream,n in enumerate((100,300)):
            x=z[['val','test'][stream]]
            assert x.shape==(3,len(p),2,n,3)
            np.testing.assert_array_equal(x[:,:,0,:,1:],x[:,:,1,:,1:])
            rng=np.random.default_rng(seed+stream)
            nq,nv=[(6,6),(9,9),(15,14)][i]
            rng.random((3*n,nq))
            if i==2:rng.normal(size=(3*n,nv))
            else:rng.random((3*n,nv))
            price=rng.uniform(.01,.18,(16,3,n)).astype('f')
            coin=rng.random((16,3,n)).astype('f')
            high=(p[None,:,4].astype(int)>>np.arange(16)[:,None])&1
            buy=coin[:,:,None,:]<(.1+.8*high.astype('f'))[:,None,:,None]
            np.testing.assert_array_equal(buy.sum(0),x[:,:,0,:,2])
            np.testing.assert_allclose((price[:,:,None,:]*buy).sum(0,dtype=float),x[:,:,0,:,1],atol=1e-10)
        stable=(p[:,6:]>0).all(1)|(p[:,6:]<0).all(1)
        individual=6*p[:,6,None]-5*p[:,7:]
        np.testing.assert_array_equal(stable,6*abs(p[:,6])>(np.sign(p[:,6,None])*individual).max(1))
        near=(p[:,3]>=.5)&(p[:,3]<=2)
        A=p[:,6]>0
        np.testing.assert_array_equal(A,p[:,3]<1)
        g=np.diff(score(z['val'],1).sum(-1),axis=2)[:,:,0]
        B=g>0
        H=np.where(stable,A,B)
        y=z['test']
        diff=np.diff((score(y,1)+score(y,2))/2,axis=2)[:,:,0,:]
        triple=np.diff(score(y,3),axis=2)[:,:,0,:]
        delta=((H.astype(int)-B.astype(int))[:,:,None]*diff).mean(1)
        for a,h in np.ndindex(3,len(p)):
            rows.append([task,alg,38100+a,*p[h,:3].astype(int),p[h,3],p[h,6],*map(int,[stable[h],near[h],A[h],B[a,h],H[a,h]]),g[a,h],*diff[a,h],*triple[a,h]])
        print(task,alg,len(p),stable.sum(),delta.mean(0).round(5))
        for name,x in zip(['mean','lower10'],delta.T):
            w=x.std(ddof=1)*t.ppf(1-.025/18,2)/np.sqrt(3)
            tests.append([task,alg,name,x.mean(),x.mean()-w,x.mean()+w,sum(x>0)])
for f,data in [('pairs',rows),('tests',tests)]:
    with (q/(f+'.csv')).open('w',newline='') as stream:csv.writer(stream,lineterminator='\n').writerows(data)
x=np.array([r[8:] for r in rows[1:]],float)
print('intervals',sum(r[4]>0 for r in tests[1:]),sum(r[5]<0 for r in tests[1:]))
for label,mask in [('all',x[:,0]>=0),('near',x[:,1]>0),('far',x[:,1]==0),('stable',x[:,0]>0),('unstable',x[:,0]==0)]:
    a=x[mask]
    g=a[:,6:8].sum(1)
    err=(a[:,2:5]!=(g>0)[:,None])
    print(label,len(a),a[:,0].sum(),err.sum(0),(err*abs(g[:,None])).mean(0).round(5),'ties',sum(g==0))
