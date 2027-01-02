import json,hashlib
from branch_stats import Path,write,np,t
q=Path('gravity')
for f,h in json.loads((q/'lock.json').read_text()).items():
    assert hashlib.sha256((Path('..')/f).read_text().encode()).hexdigest()==h
tests=[['task','delay','factor','reference','endpoint','estimate','lo','hi','wins','ties']]
cells=[['task','delay','factor','condition','method','mean','tail','bill']]
for k in ['pendulum','cart']:
    for lag in [0,1]:
        data=[]
        for b in range(2):
            path=f'{k}{lag}{b}.npz'
            z=np.load('latency/'+path)['data'][0,:10].astype(float).reshape(5,2,30,3)
            pick=(z[...,0]+.5*z[...,1]).argmax(1)
            y=np.load(q/path)['data'].astype(float)
            assert y.shape==(2,2,10,30,3) and np.isfinite(y).all()
            data.append(y[:,:,np.arange(5)[:,None]*2+pick,np.arange(30)])
        x=np.concatenate(data,3)
        labels=['angle','time','roots','neutral','fine']
        for h,factor in enumerate([.8,1.2]):
            assert np.any(x[h,1]!=x[h,0])
            for j,name in enumerate(labels):
                for u,condition in enumerate(['standard','shifted']):
                    cells.append([k,lag,factor,condition,name,*x[h,u,j].mean(0)])
            for j,l in [(4,0),(4,1),(2,1),(3,1)]:
                d=x[h,1,0,:,l]-x[h,1,j,:,l]
                assert d.shape==(60,)
                w=t.ppf(1-.025/32,59)*d.std(ddof=1)/np.sqrt(60)
                tests.append([k,lag,factor,labels[j],['mean','tail'][l],d.mean(),d.mean()-w,d.mean()+w,sum(d>0),sum(d==0)])
assert len(tests)==33
write(q/'tests.csv',tests)
write(q/'cells.csv',cells)
for j in range(4):
    rows=tests[1+j::4]
    print(*rows[0][3:5],sum(r[6]>0 for r in rows),sum(r[7]<0 for r in rows),np.round([r[5] for r in rows],5))
