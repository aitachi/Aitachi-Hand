from world import *
import json

folder=Path('phase')
def sha(p):
    return hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text().encode()).hexdigest()

@t.no_grad()
def run(e,z,seed,n,lag,scale,pick=None):
    e.start(n,seed)
    if pick is None:
        shifts=np.broadcast_to(np.arange(H),(3,n,H))
    else:
        shifts=np.zeros((3,n,3),dtype=int)
        shifts[:,:,1]=pick[:,None]
        shifts[:,:,2]=np.random.default_rng(seed+500).integers(H,size=(3,n))
    arms=shifts.shape[-1]
    e.x=np.repeat(e.x,arms,axis=0)
    e.n=n*arms
    src=(np.arange(H)[:,None,None,None]-shifts)%H
    idx=t.as_tensor(src.reshape(H,3,-1,1),device=D)
    def move(a):
        return a.repeat_interleave(arms,2).gather(0,idx)
    e.p=move(e.p)
    e.coin=move(e.coin)
    benefit=gpu(z['tail']+z['neutral'])
    curve=gpu(z['charge'])
    rows=t.arange(3,device=D)[:,None]
    out=t.zeros((3,n*arms,3),device=D)
    for j in range(H):
        e.obs(j,scale)
        c=e.price[:,:,0]
        k=idx[j,:,:,0]
        i=(100*c).floor().long()
        f=100*c-i
        charge=(1-f)*curve[rows,k,i]+f*curve[rows,k,i+1]
        p=.1+.8*(benefit[rows,k]>c+charge).float().unsqueeze(-1)
        if lag:
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=past
            past=now
            original=e.act
            e.act=lambda obs,d,offset:original(obs,grant if j else t.zeros_like(d),offset)
        r,d=e.transition(j,p)
        if lag:
            grant=d
            e.act=original
        out+=t.cat((r,e.price*d,d),2)
    y=out.view(3,n,arms,3).transpose(1,2).cpu().numpy()
    assert np.isfinite(y).all()
    assert abs(y[...,1:]-y[:,:1,:,1:]).max()<2e-6
    return y

def choose(x):
    y=x[...,0].astype(float)
    return (y.mean(-1)+np.sort(y,axis=-1)[...,:10].mean(-1)).argmax(1)

if __name__=='__main__':
    paths=[Path(p) for p in ('world.py','phase.py','phase.md')]+sorted(Path('data').glob('*.npz'))
    lock={str(p).replace(chr(92),'/'):sha(p) for p in paths}
    if not folder.exists():
        folder.mkdir()
        (folder/'lock.json').write_text(json.dumps(lock))
    assert json.loads((folder/'lock.json').read_text())==lock
    for i,task in enumerate(TASKS):
        for a,alg in enumerate(ALGS):
            name=task+'_'+alg
            dest=folder/(name+'.npz')
            if dest.exists():continue
            seed=61300000+i*100000+a*10000
            e=World(task,alg)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            z=dict(np.load('data/'+name+'.npz'))
            val=np.stack([run(e,z,seed,100,l,1) for l in (0,1)])
            picks=np.stack([choose(v) for v in val])
            y=np.stack([[run(e,z,seed+s,400,l,s,picks[l]) for s in (1,2)] for l in (0,1)])
            e.close()
            np.savez_compressed(dest,val=val,picks=picks,y=y,seed=seed)
            print(name,picks.tolist(),flush=True)
