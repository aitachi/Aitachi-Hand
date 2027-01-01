from world import *
import json
q=Path('exchange')
def design(task,alg):
    src=[np.load(f'data/{k}_{alg}.npz') for k in TASKS if k!=task]
    def get(name):return np.concatenate([z[name] for z in src]).astype(float)[:,:15]
    b=get('neutral')
    c=np.linspace(.01,.18,171)
    d=get('tail')-np.array([[np.interp(c,np.arange(55)*.01,y).mean() for y in a] for a in get('charge')])
    m=b.mean(0)
    g=d.mean(0)
    order=np.argsort(-m)
    pairs=[]
    for k in range(1,15):
        swaps=[((m[i]-m[j])/(g[j]-g[i]),i,j) for i in order[:k] for j in order[k:] if g[j]>g[i]]
        if not swaps:continue
        w,i,j=min(swaps)
        scores=(b+d)[:,j]-(b+d)[:,i]
        p=sum(1<<a for a in order[:k])
        pairs.append([k,i,j,w,p,p-(1<<i)+(1<<j),scores.mean(),*((scores.sum()-scores)/5)])
    return np.array(pairs)

@t.no_grad()
def run(e,seed,n,pairs):
    e.start(n,seed)
    m=len(pairs)*2
    e.x=np.repeat(e.x,m,axis=0)
    e.n=n*m
    perm=np.tile(np.arange(16)[:,None],(1,m))
    for a,row in enumerate(pairs):
        i,j=row[1:3].astype(int)
        perm[[i,j],2*a+1]=[j,i]
    idx=t.as_tensor(perm,device=D)[:,None,None,:,None].expand(-1,3,n,-1,1)
    def move(x):
        return x.unsqueeze(3).expand_as(idx).gather(0,idx).reshape(16,3,n*m,1)
    e.coin=move(e.coin)
    e.p=move(e.p)
    keys=t.as_tensor(pairs[:,4:6].astype(int),device=D).reshape(1,1,m).expand(3,n,m).reshape(3,n*m,1)
    out=t.zeros((3,n*m,3),device=D,dtype=t.float64)
    grant=t.zeros((3,n*m,1),device=D)
    for j in range(16):
        e.obs(j)
        order=(e.coin[j]<(.1+.8*((keys>>j)&1).float())).float()
        now=e.o[:,:,e.k:].clone()
        if j:e.o[:,:,e.k:]=prev
        prev=now
        price=e.price
        e.price=t.zeros_like(price)
        r,d=e.transition(j,grant)
        assert t.equal(d,grant)
        out+=t.cat([r,order*price,order],2)
        grant=order
    y=out.view(3,n,m//2,2,3).permute(0,2,3,1,4).cpu().numpy()
    np.testing.assert_array_equal(y[:,:,0,:,1:],y[:,:,1,:,1:])
    assert np.isfinite(y).all()
    return y

if __name__=='__main__':
    files=[Path(f) for f in ('exchange.md','exchange.py','world.py','canonical/margins.csv')]+sorted(Path('data').glob('*.npz'))
    lock={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in files}
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(lock))
    assert json.loads((q/'lock.json').read_text())==lock
    for i,k in enumerate(TASKS):
        for j,a in enumerate(ALGS):
            name=k+'_'+a
            dest=q/(name+'.npz')
            if dest.exists():continue
            pairs=design(k,a)
            e=World(k,a)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            seed=101700000+100000*i+10000*j
            val=run(e,seed,100,pairs)
            test=run(e,seed+1,300,pairs)
            e.close()
            np.savez_compressed(dest,seed=seed,pairs=pairs,val=val,test=test)
            print(name,len(pairs),flush=True)
