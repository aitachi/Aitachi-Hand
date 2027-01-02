"""Ant optional measurement. Run from risk. Collect source then stop for fitting."""
import world,sys,json,hashlib
from world import t,np,gpu,World,Path,D,ALGS,H
from hopper import ridge
def free(q,prev,last,j):
    return t.cat([q,prev,(q-prev)/.05,last,t.full_like(q[:,:,:1],float(j==0))],-1)
def move(e,j,q,v):
    e.o=t.cat([q,v],-1)
    d=t.ones_like(q[:,:,:1])
    a=e.act(e.o,d,13)
    r,b=e.transition(j,d)
    assert t.equal(d,b)
    return a,r.squeeze(-1)
base=Path('antstop')
roots=[world.ROOT, Path('../../../regret/weights')]
def seed(lag,bank,shift,alg):
    return 352410000+lag*1000000+bank*100000+shift*10000+alg*100
def check_lock():
    paths=[Path(x) for x in ['antstop.md','antstop.py','world.py','hopper.py','walker/review.md','walker_fit.py','deadline.py']]
    paths.extend(r/f'ant_{a}_{i}_weights.npz' for r in roots for a in ALGS for i in range(38100,38103))
    h={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in paths}
    assert len(set(h.values()))==len(paths)
    if not base.exists():
        base.mkdir()
        (base/'lock.json').write_text(json.dumps(h))
    assert json.loads((base/'lock.json').read_text())==h
def environment(i,other,shift):
    world.ROOT=roots[int(other)]
    try:e=World('ant',ALGS[i])
    finally:world.ROOT=roots[0]
    assert e.m.nv==14 and e.m.nu==8 and e.env.dt==.05
    actor=e.act
    if shift:
        def act(x,d,k):
            return actor(x.roll(shift,0),d.roll(shift,0),k).roll(-shift,0)
        e.act=act
    return e
def setup(e,s,n,m,noise):
    e.start(n,s)
    e.x=np.repeat(e.x,m,axis=0)
    e.n=n*m
    e.coin=t.zeros((H,3,e.n,1),device=D)
    e.p=t.zeros_like(e.coin)
    return np.random.default_rng(s+1).normal(0,noise,(H-1,3*n,8))
def teacher(i):
    s=seed(0,0,0,i)
    e=environment(i,False,0)
    setup(e,s,160,1,0)
    buy=gpu((np.random.default_rng(s+2).random((H,3,160,1))<.5).astype(float))
    rows=[]
    for j in range(H):
        e.obs(j)
        assert e.k==13
        q,v=e.o[:,:,:13],e.o[:,:,13:]
        if j==0:prev=q;last=t.zeros_like(q[:,:,:8]);lastv=t.zeros_like(v)
        rows.append([free(q,prev,last,j),lastv,v])
        last,_=move(e,j,q,v*buy[j])
        prev,lastv=q,v
    e.close()
    return [t.stack(z,0) for z in zip(*rows)]
def learn():
    rows=[teacher(i) for i in range(3)]
    u=[];d=[]
    for fold in range(3):
        ix=[k for k in range(3) if k!=fold]
        f,p,v=[t.cat([a[:,ix] for a in items],1) for items in zip(*rows)]
        u.append(ridge(f,v))
        d.append(ridge(t.cat([f,p],-1)[1:],v[1:]))
    return t.stack(u),t.stack(d)
def predict(f,w):
    return (t.bmm(f,w[:,:-1])+w[:,-1:]).clamp(-10,10)
def file(lag,b,k,i):return base/f'bank{lag}{b}{k}{i}.npz'
def collect(lag,b,k,i,model,spoof=False):
    assert (k!=0)==(b<3)
    s=seed(lag,b,k,i)
    n={1:80,2:40,3:60,4:200,5:200}[b]
    m=H+1-lag
    e=environment(i,b>=3,k)
    eps=setup(e,s,n,m,.4 if b==5 else 0.)
    # Index zero never orders, index j+1 pays exactly once at j.
    arm=t.arange(m,device=D)[None,None,:].expand(3,n,m).reshape(3,n*m,1)
    rows=[];positions=[];controls=[]
    err=t.tensor(0.,device=D)
    for j in range(H):
        if j:e.x[:,-8:]+=np.repeat(eps[j-1],m,axis=0)
        e.obs(j)
        q,v=e.o[:,:,:13],e.o[:,:,13:]
        if j==0:prev=q;last=t.zeros_like(q[:,:,:8]);lastv=t.zeros_like(v)
        f=free(q,prev,last,j)
        no=predict(f,model[0])
        paid=arm==j+1
        if spoof:v=t.where(paid,v,t.full_like(v,7.875))
        if lag:
            estimate=predict(t.cat([f,lastv],-1),model[1])
            use=t.where((arm==j)&(arm>0),estimate,no)
        else:use=t.where(paid,v,no)
        last,r=move(e,j,q,use)
        q0=q.reshape(3,n,m,-1)
        # Before a purchase all free histories must equal the never-treated branch.
        if j+1<m:err=t.maximum(err,(q0[:,:,j+1:]-q0[:,:,:1]).abs().max())
        positions.append(q0[:,:,0])
        controls.append(last.reshape(3,n,m,-1)[:,:,0])
        rows.append(r.reshape(3,n,m))
        prev,lastv=q,t.where(paid,v,t.zeros_like(v))
    e.close()
    assert err.item()<=1e-6,err
    return dict(seed=s,source_index=(np.arange(3)+k)%3,pre_error=err.item(),
        q=t.stack(positions,2).cpu().numpy(),a=t.stack(controls,2).cpu().numpy(),
        utility=t.stack(rows,3).cpu().numpy())
@t.no_grad()
def run(mode):
    check_lock()
    if mode=='source':
        model=learn()
        path=base/'observer.npz'
        if path.exists():
            old=np.load(path)
            for j,x in enumerate(model):np.testing.assert_array_equal(x.cpu().numpy(),old[f'arr_{j}'])
        else:np.savez_compressed(path,*[x.cpu().numpy() for x in model])
    else:
        from antstop_fit import verify
        verify()
        model=[gpu(x) for x in np.load(base/'observer.npz').values()]
    assert mode in ('source','target','probe')
    for lag in (0,1):
        for b in ([1,2,3] if mode=='source' else [4,5]):
            for k in ([1,2] if b<3 else [0]):
                for i in range(3):
                    f=file(lag,b,k,i)
                    if mode=='probe':
                        if i!=((lag*2+b-4)%3):continue
                        d=collect(lag,b,k,i,model,True)
                        for key,v in d.items():np.testing.assert_array_equal(np.load(f)[key],v)
                    elif not f.exists():
                        np.savez_compressed(f,**collect(lag,b,k,i,model))
                    print(mode,f,flush=True)
if __name__=='__main__':run(sys.argv[1])
