from exchange import *
from allocate import features,dp,expected,budget
folder=Path('jack')
names=['J30','uniform','variance','H20','J20','H30']

def pilot_stats(p):
    assert p.shape[2]==20
    raw=features(p).sum(-1)
    paired=raw[:,1]-raw[:,0]
    shifted=0
    for s in [1,2]:
        r=p[...,0]-s*p[...,1]
        a=np.sort(r,axis=-1)
        cutoff=.1*a[...,1:2]+.9*a[...,2:3]
        shifted=shifted+.5*(r+10*np.minimum(0,r-cutoff))
    return np.stack([paired.mean(1),paired.std(1,ddof=1),(shifted[:,1]-shifted[:,0]).std(1,ddof=1)],-1)

def choose(bank,pairs):
    p=bank[:,:,:20]
    stats=pilot_stats(p)
    g,h,j=stats.T
    old=budget(p,pairs)
    def constrained(sd):
        v=expected(g,sd)
        v[:,0]=-np.inf
        return dp(v)
    n=np.stack([constrained(j),old[1],old[2],old[0],dp(expected(g,j)),constrained(h)])
    assert (n.sum(1)==40*len(pairs)).all() and n[[0,5]].min()>=30
    act=np.empty_like(n)
    for l,row in enumerate(n):
        for c in np.unique(row):
            take=row==c
            u=features(bank[take,:,:c]).sum(-1).mean(-1)
            act[l,take]=u[:,1]>u[:,0]
    return n,act,stats

if __name__=='__main__':
    files=[Path(f) for f in ('jack.md','jack.py','allocate.py','world.py','exchange.py')]+sorted(Path('data').glob('*.npz'))
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    if not folder.exists():
        folder.mkdir()
        (folder/'lock.json').write_text(json.dumps(lock))
    assert json.loads((folder/'lock.json').read_text())==lock
    for i,k in enumerate(TASKS):
        for j,a in enumerate(ALGS):
            name=k+'_'+a
            dest=folder/(name+'.npz')
            if dest.exists():continue
            pairs=design(k,a)
            np.testing.assert_array_equal(pairs,np.load('exchange/'+name+'.npz')['pairs'])
            seed=124900000+100000*i+10000*j
            e=World(k,a)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            bank=np.stack([run(e,seed+l,60,pairs) for l in range(4)])
            choices=[[choose(x,pairs) for x in b] for b in bank]
            n,act,stats=[np.stack([[r[l] for r in b] for b in choices]) for l in range(3)]
            test=run(e,seed+10,300,pairs)
            e.close()
            np.savez_compressed(dest,seed=seed,pairs=pairs,bank=bank,n=n,act=act,stats=stats,test=test)
            print(name,len(pairs),flush=True)
