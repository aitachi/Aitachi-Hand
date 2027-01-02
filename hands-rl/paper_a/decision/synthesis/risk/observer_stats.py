from branch_stats import Path,write,np,t
import json,hashlib
q=Path('observer')
for f,h in json.loads((q/'lock.json').read_text()).items():
    assert hashlib.sha256((Path('..')/f).read_text().encode()).hexdigest()==h
tests=[['task','delay','observer','endpoint','difference','lo','hi','wins','ties']]
cells=[['task','delay','profile','method','mean','tail','bill','physical_loss']]
for k in ['pendulum','cart']:
    for lag in [0,1]:
        x=np.load(q/f'{k}{lag}.npz')['data']
        assert x.shape==(60,3,4,4) and np.isfinite(x).all()
        np.testing.assert_allclose(x[...,0]+x[...,2]+x[...,3],0,atol=1e-12)
        np.testing.assert_allclose(x[:,:,1,3],x[:,:,3,3],atol=1e-12)
        a=x.mean(1)
        for j,label in enumerate(['angle','ideal','noisy','always']):
            for h,profile in enumerate(['nominal','double','fast','primary']):
                cells.append([k,lag,profile,label,*(a[:,j] if h==3 else x[:,h,j]).mean(0)])
            if j in (1,2):
                for i,ep in enumerate(['mean','tail']):
                    d=a[:,j,i]-a[:,0,i]
                    w=t.ppf(1-.025/16,59)*d.std(ddof=1)/np.sqrt(60)
                    tests.append([k,lag,label,ep,d.mean(),d.mean()-w,d.mean()+w,sum(d>0),sum(d==0)])
                    print(k,lag,label,ep,np.round(tests[-1][4:7],5))
write(q/'tests.csv',tests)
write(q/'cells.csv',cells)
