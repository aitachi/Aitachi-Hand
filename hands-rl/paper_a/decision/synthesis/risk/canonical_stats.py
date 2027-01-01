from pathlib import Path
import json,csv,hashlib
import numpy as np
from scipy.stats import t
q=Path('canonical')
for k,v in json.loads((q/'lock.json').read_text()).items():
    p=Path(k)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==v
names=['risk','mean','prefix','spread','risk6','mean6','prefix6','spread6']
cells=[['task','algorithm','motor','method','k','mask','price','mean','tail','bill','orders']]
tests=[['task','algorithm','endpoint','estimate','lo','hi','positive']]
val=test=pad=0
same=np.zeros(8,int)
diff=[]
def stats(r):
    k=r.shape[-1]//10
    cut=np.partition(r,k-1,axis=-1)[...,k-1]
    tail=cut-10*np.maximum(cut[...,None]-r,0.).mean(-1)
    np.testing.assert_allclose(tail,np.sort(r,axis=-1)[...,:k].mean(-1),atol=1e-10)
    return np.stack([r.mean(-1),tail],-1)
tasks=['hopper','walker','ant']
for i,task in enumerate(tasks):
    for j,alg in enumerate(['ppo','sac','td3']):
        z=np.load(q/(task+'_'+alg+'.npz'))
        seed=91600000+100000*i+10000*j
        assert seed==z['seed']
        codes=z['codes']
        assert codes.shape==(4,16)
        for c in codes:
            assert all(int(x).bit_count()==k and 0<=x<32768 for k,x in enumerate(c))
            assert all((a&b)==a for a,b in zip(c,c[1:]))
        assert np.array_equal(codes[2],2**np.arange(16)-1)
        # Separate ranking reconstruction via trapezoid-free linear interpolation.
        src=[np.load('data/'+k+'_'+alg+'.npz') for k in tasks if k!=task]
        def avg(name):return np.concatenate([v[name] for v in src]).astype(float).mean(0)
        c=np.arange(10,181)/1000
        lo=np.arange(10,181)//10
        f=np.arange(10,181)%10/10
        v=avg('charge')
        g=avg('neutral')+avg('tail')-np.mean(c+(1-f)*v[:,lo]+f*v[:,lo+1],1)
        for code,score in zip(codes,[g,avg('neutral')]):
            assert np.array_equal(np.diff(code),2**np.argsort(-score[:15]))
        u=np.unique(codes)
        val+=3*80*len(u)
        x=z['v']
        assert x.shape==(3,len(u),80,3)
        a=stats(x[...,0]-x[...,1]).sum(-1)
        picks=a[:,np.searchsorted(u,codes)].argmax(-1)
        np.testing.assert_array_equal(picks,z['picks'])
        sel=np.column_stack([codes[np.arange(4),picks],np.tile(codes[:,6],(3,1))])
        np.testing.assert_array_equal(sel,z['sel'])
        y=z['test']
        assert y.shape==(3,8,500,3)
        counts=[]
        for m,r in enumerate(sel):
            counts.append(len(set(r)))
            for h in range(8):
                np.testing.assert_array_equal(y[m,h],y[m,list(r).index(r[h])])
        same+=(sel==sel[:,:1]).sum(0)
        test+=500*sum(counts)
        pad+=500*(3*max(counts)-sum(counts))
        for n,o,mask in [(80,x,np.tile(u,(3,1))),(500,y,sel)]:
            rng=np.random.default_rng(seed+int(n==500))
            nq,nv=[(6,6),(9,9),(15,14)][i]
            rng.random((3*n,nq))
            if i==2:rng.normal(size=(3*n,nv))
            else:rng.random((3*n,nv))
            price=rng.uniform(.01,.18,(16,3,n)).astype('f')
            coin=rng.random((16,3,n)).astype('f')
            high=(mask[None,:,:,None]>>np.arange(16)[:,None,None,None])&1
            d=coin[:,:,None,:] < (.1+.8*high.astype('f'))
            np.testing.assert_array_equal(o[...,2],d.sum(0))
            np.testing.assert_allclose(o[...,1],(price[:,:,None,:]*d).sum(0,dtype=float),atol=1e-10)
        values=[]
        for s in (1,2,3):
            a=stats(y[...,0]-s*y[...,1])
            values.append(a)
            for m,h in np.ndindex(3,8):
                cells.append([task,alg,38100+m,names[h],int(sel[m,h]).bit_count(),sel[m,h],s,*a[m,h],s*y[m,h,:,1].mean(),y[m,h,:,2].mean()])
        v=np.mean(values[:2],0)
        diff.append(v.mean(0))
        d=v[:,0]-v[:,2]
        print(task,alg,d.mean(0).round(4),(sel[:,0]==sel[:,2]).sum())
        for name,r in zip(['mean','tail'],d.T):
            w=t.ppf(1-.025/18,2)*r.std(ddof=1)/np.sqrt(3)
            tests.append([task,alg,name,r.mean(),r.mean()-w,r.mean()+w,int(sum(r>0))])
print('val,test,pad,same',val,test,pad,same)
print('bounds',sum(x[4]>0 for x in tests[1:]),sum(x[5]<0 for x in tests[1:]))
for k in [1,2,3,6]:
    d=np.array(diff)[:,0 if k<4 else 4]-np.array(diff)[:,k]
    print(k,(d>0).all(1).sum(),(d<0).all(1).sum())
for name,data in [('cells',cells),('tests',tests)]:
    with (q/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(data)
