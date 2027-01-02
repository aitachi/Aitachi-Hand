"""Single holdout bank. Compute all pilot recommendations before touching a new path."""
from jack import choose,World,design,run,TASKS,ALGS
from crossed_stats import parts,score,write
import numpy as np
from pathlib import Path
import hashlib,json

root=Path("split")
options=np.array([(4,2),(2,3),(6,1)])
def variance(v):
    c,t=options.T
    a,b,h=v
    return a/c+b/t+h/(c*t)

def choices(x,p):
    rec=[[choose(m,p) for m in b] for b in x]
    return [np.stack([[r[k] for r in b] for b in rec]) for k in range(3)]

def matrices(act,y):
    u=(score(y,1)+score(y,2))/2
    g=u[:,:,:,1]-u[:,:,:,0]
    for k,name in [(1,'uniform'),(5,'H30'),(2,'variance')]:
        d=act[:,:,0].astype(float)-act[:,:,k]
        z=np.einsum("cmk,tmke->cte",d,g)/np.prod(d.shape[1:])
        for i,ep in enumerate(['mean','tail']):
            yield name,ep,z[...,i]

def pilot():
    rows=[['cell','reference','endpoint','a','b','h','forecast','additive']]
    for k in TASKS:
        for a in ALGS:
            name=k+'_'+a
            p=design(k,a)
            cal=[];test=[]
            for f in ('allocation','jack'):
                z=np.load(f+'/'+name+'.npz')
                np.testing.assert_array_equal(p,z['pairs'])
                cal.extend(z['bank'])
                test.extend([z['test'][...,i:i+120,:] for i in [0,120]])
            act=choices(cal,p)[1]
            for ref,ep,x in matrices(act,np.stack(test)):
                v=parts(x)[0]
                rows.append([name,ref,ep,*v,variance(v).argmin(),variance(v*[1,1,0]).argmin()])
    return rows

def simulate():
    rows=pilot()
    root.mkdir(exist_ok=True)
    if not (root/'pilot.csv').exists():write(root/'pilot.csv',rows)
    files=[Path(f) for f in ('split.md','split.py','split/pilot.csv','crossed_stats.py','tail_audit.py','jack.py','allocate.py','world.py','exchange.py')]
    files+=[f for d in ('data','allocation','jack') for f in sorted(Path(d).glob('*.npz'))]
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    if not (root/'lock.json').exists():(root/'lock.json').write_text(json.dumps(lock))
    assert json.loads((root/'lock.json').read_text())==lock
    print('pilot fixed',flush=True)
    for i,k in enumerate(TASKS):
        for j,a in enumerate(ALGS):
            name=k+'_'+a
            dest=root/(name+'.npz')
            if dest.exists():continue
            p=design(k,a)
            seed=173910000+10000*i+100*j
            e=World(k,a)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            bank=np.stack([run(e,seed+l,60,p) for l in range(6)])
            n,act,stats=choices(bank,p)
            test=np.stack([run(e,seed+l+10,120,p) for l in range(4)])
            e.close()
            np.savez_compressed(dest,seed=seed,pairs=p,bank=bank,n=n,act=act,stats=stats,test=test)
            print(name,len(p),flush=True)
if __name__=='__main__':simulate()
