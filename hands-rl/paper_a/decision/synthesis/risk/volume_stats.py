from pathlib import Path
import numpy as np,hashlib,json,csv
from scipy.stats import t
q=Path('volume')
for f,h in json.loads((q/'lock.json').read_text()).items():
    p=Path(f)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h
def score(x):
    np.testing.assert_allclose(x[...,0]+x[...,1],x[...,3],atol=1e-10)
    r=x[...,0]
    k=r.shape[-1]//10
    cut=np.partition(r,k-1,axis=-1)[...,k-1]
    tail=cut-10*np.maximum(cut[...,None]-r,0).mean(-1)
    np.testing.assert_allclose(tail,np.sort(r,axis=-1)[...,:k].mean(-1),atol=1e-10)
    return np.stack([r.mean(-1),tail,*[x[...,i].mean(-1) for i in range(1,4)]],-1)
names='rank prefix phase price prefix_at_rank rank_at_prefix rank6 prefix6 guarded_rank guarded_price'.split()
rows=[['motor','profile','policy','option','mean','tail','bill','count','physical']]
values=[]
for b in range(4):
    z=np.load(q/f'b{b}.npz')
    assert z['seed']==81500000+1000*b
    v=z['val']
    np.testing.assert_array_equal(v[:,:16,:,1:3],v[:,16:32,:,1:3])
    p=score(v)[...,:2].sum(-1).reshape(3,4,16).argmax(-1)
    np.testing.assert_array_equal(p,z['p'])
    a=score(z['check'])[...,:2]
    ok=(a>a[:,:,1:2]).all((0,3))
    np.testing.assert_array_equal(ok,z['accept'])
    y=z['test']
    assert y.shape==(3,3,8,500,4)
    np.testing.assert_array_equal(y[:,:,[0,1,6],:,1:3],y[:,:,[4,5,7],:,1:3])
    for s in range(3):
        rng=np.random.default_rng(int(z['seed'])+11+s)
        rng.random((2,1500,6))
        c=rng.uniform(.01,.18,(16,3,500)).astype('f')*(s+1)
        u=rng.random(c.shape).astype('f')
        for i in (0,1,3,6):
            k=p[:,min(i,3)][None,:,None] if i!=6 else 6
            active=c<=k*.012 if i==3 else np.arange(16)[:,None,None]<k
            active[-1]=False
            d=u<np.where(active,.9,.1)
            np.testing.assert_array_equal(d.sum(0),y[s,:,i,:,2])
            np.testing.assert_allclose((c*d).sum(0,dtype=float),y[s,:,i,:,1],atol=1e-10)
    a=score(y)
    opts=np.column_stack([p,p[:,0],p[:,1],[6]*3,[6]*3])
    for j in (0,3):
        a=np.concatenate([a,np.where(ok[None,:,j,None,None],a[:,:,j:j+1],a[:,:,1:2])],2)
        opts=np.column_stack([opts,ok[:,j].astype(int)])
    values.append(a)
    for s,m,j in np.ndindex(3,3,10):
        rows.append([38110+b*3+m,s+1,names[j],opts[m,j],*a[s,m,j]])
    print('picks',p[:,:2].T.tolist(),'accept',ok[:,[0,3]].T.tolist())
a=np.concatenate(values,1)
v=a[:2].mean(0)
tests=[['reference','endpoint','difference','lo','hi','positive']]
for j in (2,1,3,4):
    for i,label in enumerate(['mean','tail']):
        d=v[:,0,i]-v[:,j,i]
        w=t.ppf(1-.025/8,11)*d.std(ddof=1)/np.sqrt(12)
        tests.append([names[j],label,d.mean(),d.mean()-w,d.mean()+w,int(sum(d>0))])
        print(names[j],label,np.round(tests[-1][2:],5))
for i,name in enumerate(names):print(name,v[:,i].mean(0).round(5),a[2,:,i,:2].mean(0).round(4))
for f,lines in [('cells',rows),('tests',tests)]:
    with (q/(f+'.csv')).open('w',newline='') as stream:csv.writer(stream,lineterminator='\n').writerows(lines)
