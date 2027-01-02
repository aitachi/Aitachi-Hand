"""Independent ledger and Bellman checks. NumPy plus SciPy, no CUDA."""
from pathlib import Path
import numpy as np
from scipy.stats import t
import json,csv,hashlib
q=Path('hopper')
names=['action','velocity','static','fixed','random','flexible','never','all']
groups=['PPO','SAC','TD3','heldPPO']
def write(file,rows):
    with (q/file).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
def check_source():
    for path,h in json.loads((q/'lock.json').read_text()).items():
        p=Path(path)
        assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h
def check_cut(m,h):
    z=m['z']
    assert z.shape==(h,1080,2)
    for r in range(2):
        value=[0.]
        for s in reversed(range(h)):
            new=[0.]
            for k in range(1,min(4,h-s)+1):
                if k==len(value):v=value[k-1]+np.mean(z[s,:,r])
                else:
                    gap=value[k]-value[k-1]
                    np.testing.assert_allclose(gap,m['cut'][s,k,r],atol=2e-8)
                    v=value[k]+np.maximum(z[s,:,r]-gap,0).mean()
                new.append(v)
            value=new
def controls(h):
    x=np.zeros((16,16),int)
    for j in range(4):
        start=round(j*(h-4)/3)
        x[j,start:start+4]=1
        x[j+4,[j+k*h//4 for k in range(4)]]=1
    for j,k in enumerate([0,1,2,4,6,8,12,h]):
        x[j+8,[round(i*(h-1)/max(1,k-1)) for i in range(k)]]=1
    return x
def ledger(c):
    h=16-c//2
    m=np.load(q/f'model{c}.npz')
    check_cut(m,h)
    control=controls(h)
    lines=[]
    for b in range(3):
        y=np.load(q/f'val{c}{b}.npz')
        assert np.all(y['orders']==control)
        net=y['utility'].astype('d').sum(-1)-.055*control.sum(-1)
        lines.extend(net.mean(1)+np.partition(net,9,axis=1)[:,:10].mean(1))
    pick=np.mean(lines,0).reshape(2,8).argmax(1)
    np.testing.assert_array_equal(pick,m['choice'])
    util=[];counts=[]
    for b in range(7):
        test=np.load(q/f'test{c}{b}.npz')
        u=test['utility']
        order=test['orders']
        assert u.shape==order.shape==(3,300,8,16)
        assert np.isfinite(u).all() and np.isfinite(test['scores']).all()
        assert np.isin(order,[0,1]).all() and not order[...,h:].any()
        assert (order[:,:,:5].sum(-1)==4).all()
        for i,j in [(3,pick[0]),(5,pick[1]+8),(6,8),(7,15)]:assert (order[:,:,i]==control[j]).all()
        perm=np.random.default_rng(315910000+c*1000000+30000+100*b+2).random((3,300,h))
        assert (order[:,:,4,:h]==(perm<=np.partition(perm,3,axis=-1)[...,3,None])).all()
        tag=np.argsort(-m['z'][...,0].mean(1),kind='stable')[:4]
        assert order[:,:,2,tag].all()
        pred=test['scores']
        left=np.full((3,300,2),4)
        for j in range(h):
            take=(left!=0)&((left>=h-j)|(pred[...,j]>m['cut'].astype('f')[j,left,[0,1]]))
            np.testing.assert_array_equal(take,order[:,:,:2,j])
            left-=take
        assert not left.any()
        util.extend(u.astype('d').sum(-1))
        counts.extend(order.sum(-1))
    return np.array(util),np.array(counts),pick
def run():
    check_source()
    tests=[['lag','noise','reference','endpoint','difference','lower','upper','wins','ties']]
    cells=[['lag','noise','price','motors','method','physical','bill','count','mean','tail','fixed_id','flexible_id']]
    draws=[['lag','noise','price','motors','seed','method','mean','tail','count']]
    for c in range(4):
        u,n,pick=ledger(c)
        lag,noise=c//2,.2*(c%2)
        for cost in (.055,.165):
            net=u-cost*n
            v=np.stack([net.mean(1),np.partition(net,29,axis=1)[:,:30].mean(1)],-1)
            np.testing.assert_allclose(v[...,0],u.mean(1)-cost*n.mean(1),atol=1e-10)
            for g,name in enumerate(groups):
                ix=slice(g*3,g*3+3 if g<3 else None)
                for i,key in enumerate(names):
                    ct=n[ix,:,i].mean()
                    cells.append([lag,noise,cost,name,key,u[ix,:,i].mean(),ct*cost,ct,*v[ix,i].mean(0),*pick])
                    for k,row in enumerate(v[ix,i]):
                        draws.append([lag,noise,cost,name,(38100 if g<3 else 38110)+k,key,*row,n[ix,:,i][k].mean()])
            if cost==.055:
                for j in [3,1,2,5]:
                    for l,ep in enumerate(['mean','tail']):
                        d=v[9:,0,l]-v[9:,j,l]
                        w=t.ppf(1-.025/32,11)*d.std(ddof=1)/np.sqrt(12)
                        tests.append([lag,noise,names[j],ep,d.mean(),d.mean()-w,d.mean()+w,sum(d>0),sum(d==0)])
                        print(c,names[j],ep,np.round(tests[-1][4:7],6))
    assert len(tests)==33
    for name,r in [('cells',cells),('tests',tests),('pairs',draws)]:write(name+'.csv',r)
if __name__=='__main__':run()
