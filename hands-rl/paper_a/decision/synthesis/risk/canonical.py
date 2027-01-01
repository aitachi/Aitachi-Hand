from world import *
import json
q=Path('canonical')
def menu(task,alg):
    others=[np.load(f'data/{k}_{alg}.npz') for k in TASKS if k!=task]
    def pool(key):return np.concatenate([x[key] for x in others]).astype(float).mean(0)
    c=np.linspace(.01,.18,171)
    m=pool('neutral')
    risk=m+pool('tail')-c.mean()-np.array([np.interp(c,np.arange(55)*.01,y).mean() for y in pool('charge')])
    orders=np.array([np.argsort(-risk[:15]),np.argsort(-m[:15]),np.arange(15),[7,3,11,1,5,9,13,0,2,4,6,8,10,12,14]])
    bits=np.left_shift(1,orders)
    return np.column_stack([np.zeros(4,int),bits.cumsum(1)])

@t.no_grad()
def play(e,seed,n,keys):
    e.start(n,seed)
    m=keys.shape[1]
    e.x=np.repeat(e.x,m,axis=0)
    e.n=n*m
    e.coin=e.coin.repeat_interleave(m,2)
    e.p=e.p.repeat_interleave(m,2)
    keys=t.as_tensor(keys,device=D)[:,None,:].expand(-1,n,-1).reshape(3,-1,1)
    out=t.zeros((3,n*m,3),device=D,dtype=t.float64)
    grant=t.zeros((3,n*m,1),device=D)
    for j in range(16):
        e.obs(j)
        order=(e.coin[j]<(.1+.8*((keys>>j)&1).float())).float()
        now=e.o[:,:,e.k:].clone()
        if j:e.o[:,:,e.k:]=previous
        previous=now
        price=e.price
        e.price=t.zeros_like(price)
        r,d=e.transition(j,grant)
        assert t.equal(d,grant)
        out+=t.cat([r,order*price,order],2)
        grant=order
    return out.view(3,n,m,3).transpose(1,2).cpu().numpy()

if __name__=='__main__':
    files=[Path(f) for f in ('canonical.md','canonical.py','world.py')]+sorted(Path('data').glob('*.npz'))
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(lock))
    assert json.loads((q/'lock.json').read_text())==lock
    for i,k in enumerate(TASKS):
        for j,alg in enumerate(ALGS):
            name=k+'_'+alg
            dest=q/(name+'.npz')
            if dest.exists():continue
            e=World(k,alg)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            seed=91600000+100000*i+10000*j
            codes=menu(k,alg)
            unique=np.unique(codes)
            v=play(e,seed,80,np.tile(unique,(3,1)))
            r=v[...,0]-v[...,1]
            utility=r.mean(-1)+np.sort(r,axis=-1)[...,:8].mean(-1)
            picks=utility[:,np.searchsorted(unique,codes)].argmax(-1)
            sel=np.column_stack([codes[np.arange(4),picks],np.tile(codes[:,6],(3,1))])
            counts=np.array([len(np.unique(x)) for x in sel])
            padded=np.stack([np.resize(np.unique(x),counts.max()) for x in sel])
            y=play(e,seed+1,500,padded)
            test=np.stack([y[m,np.searchsorted(np.unique(sel[m]),sel[m])] for m in range(3)])
            e.close()
            assert np.isfinite(test).all() and np.isfinite(v).all()
            np.savez_compressed(dest,codes=codes,v=v,seed=seed,picks=picks,sel=sel,counts=counts,test=test)
            print(name,len(unique),counts,picks.tolist(),flush=True)
