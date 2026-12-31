from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import t
q=Path('deadline')
for k,v in json.loads((q/'lock.json').read_text()).items():
    p=Path(k)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==v
rows=[['motor','profile','method','option','mean','lower10','bill','count','physical']]
blocks=[]
names=['phase','prefix','price','fixed','advance','uncapped']
nchange=0
for b in range(4):
    z=np.load(q/f'b{b}.npz')
    assert z['seed']==71400000+b*1000
    x=z['val'][...,0]
    p=(x.mean(-1)+np.partition(x,9,axis=-1)[...,:10].mean(-1)).reshape(3,3,16).argmax(-1)
    np.testing.assert_array_equal(p,z['picks'])
    y=z['y']
    assert y.shape==(3,3,6,500,4)
    np.testing.assert_allclose(y[...,0]+y[...,1],y[...,3],atol=1e-10)
    np.testing.assert_array_equal(y[:,:,0,:,3],y[:,:,5,:,3])
    extra=y[:,:,5,:,2]-y[:,:,0,:,2]
    assert np.isin(extra,[0,1]).all()
    nchange+=extra.sum()
    for s in range(3):
        rng=np.random.default_rng(int(z['seed'])+1+s)
        rng.uniform(-1,1,(1500,6))
        rng.uniform(-1,1,(1500,6))
        prices=rng.uniform(.01,.18,(16,3,500)).astype('f')*(s+1)
        coins=rng.random((16,3,500)).astype('f')
        np.testing.assert_allclose(y[s,:,5,:,1]-y[s,:,0,:,1],prices[-1]*extra[s],atol=1e-12)
        for arm in (1,2):
            gate=p[:,arm][None,:,None]
            hit=np.arange(16)[:,None,None]<gate if arm==1 else prices<=gate*(.18/15)
            hit[-1]=False
            d=coins<np.where(hit,.9,.1)
            np.testing.assert_array_equal(d.sum(0),y[s,:,arm,:,2])
            np.testing.assert_allclose((prices*d).sum(0,dtype=float),y[s,:,arm,:,1],atol=1e-10)
    r=y[...,0]
    eta=np.partition(r,49,axis=-1)[...,49]
    tail=eta-10*np.maximum(eta[...,None]-r,0.).mean(-1)
    np.testing.assert_allclose(tail,np.sort(r,axis=-1)[...,:50].mean(-1),atol=1e-10)
    assert np.all(tail[:,:,0]>=tail[:,:,5]-1e-10)
    a=np.stack([r.mean(-1),tail,*[y[...,i].mean(-1) for i in (1,2,3)]],-1)
    blocks.append(a)
    for s,m,j in np.ndindex(3,3,6):
        rows.append([38110+3*b+m,s+1,names[j],[*p[m],0,15,p[m,0]][j],*a[s,m,j]])
a=np.concatenate(blocks,axis=1)
v=a[:2].mean(0)
print('changes',nchange,'primary followed by triple',names)
print(v.mean(0).round(5),a[2].mean(0).round(5))
tests=[['reference','endpoint','difference','lo','hi','wins']]
for j in (1,2):
    for k,name in enumerate(['mean','lower10']):
        x=v[:,0,k]-v[:,j,k]
        w=x.std(ddof=1)*t.ppf(1-.025/4,11)/np.sqrt(12)
        tests.append([names[j],name,x.mean(),x.mean()-w,x.mean()+w,int(sum(x>0))])
        print(tests[-1])
for name,y in [('cells',rows),('tests',tests)]:
    with (q/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(y)
