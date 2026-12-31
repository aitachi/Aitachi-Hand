"""Independent recomputation from stored episode outcomes. No training."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from scipy.stats import t
def records(path):
    with Path(path).open() as f:return list(csv.DictReader(f))
def motor():
    stats=records('contrasts.csv')
    assert len(stats)==36
    count=0
    for name in Path('tests').glob('*.npz'):
        task,alg=name.stem.split('_')
        info=json.loads(Path('data/'+name.stem+'.json').read_text())
        for j,v in enumerate(info['motor']):
            assert hashlib.sha256(Path(f'../../../dva/runs/{task}_{alg}_{38100+j}_weights.npz').read_bytes()).hexdigest()==v
        coef=np.load('data/'+name.stem+'.npz')
        c=coef['charge'].astype(float)
        assert c.shape==(3,16,55)
        assert np.isfinite(c).all() and np.min(np.diff(c,axis=2))>=-1e-6 and np.all(c[:,:,0]==0)
        z=np.load(name)
        a=z['results']
        assert np.allclose(a[...,2],a[...,2].round())
        assert np.max(a[...,2])<=16
        assert np.all(a[...,1]>=.01*a[...,2]-1e-5)
        assert np.all(a[...,1]<=np.arange(1,4)[:,None,None,None]*.18*a[...,2]+1e-5)
        returns=a[...,0].astype(float)
        # Empirical expected shortfall from the optimized positive-part form.
        q=np.quantile(returns,.1,axis=-1,method='lower')
        lower=q-10*np.maximum(q[...,None]-returns,0).mean(-1)
        np.testing.assert_allclose(lower,np.sort(returns,axis=-1)[...,:40].mean(-1),atol=1e-10)
        for row in stats:
            if (task,alg)!=(row['task'],row['algorithm']):continue
            y=(lower if row['endpoint']=='lower10' else returns.mean(-1)).mean(0)
            d=y[:,2]-y[:,1 if row['reference']=='mean' else 3]
            radius=t.ppf(1-.05/72,2)*np.std(d,ddof=1)/np.sqrt(3)
            np.testing.assert_allclose([d.mean(),d.mean()-radius,d.mean()+radius],[float(row[k]) for k in ['difference','lo','hi']],rtol=1e-7,atol=1e-9)
            count+=1
    assert count==36
    print('PASS 27 motor hashes, costs, empirical CVaR identities and 36 intervals')
def price():
    d=records('pricing/pairs.csv')
    tests=records('pricing/tests.csv')
    assert len(tests)==16
    for r in tests:
        def get(k):
            return np.array([float(i[r['endpoint']]) for i in d if i['method']==k and (i['task'],i['broad'])==(r['task'],r['broad'])])
        a=get('w25')-get(r['reference'])
        assert len(a)==30
        radius=t.ppf(1-.025/16,29)*a.std(ddof=1)/np.sqrt(30)
        np.testing.assert_allclose([a.mean(),a.mean()-radius,a.mean()+radius],[float(r[k]) for k in ['difference','lo','hi']])
    print('PASS pricing 16 tests')
if __name__=='__main__':
    motor()
    if Path('pricing/tests.csv').exists():price()
