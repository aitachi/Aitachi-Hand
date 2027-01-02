"""One locked Hopper experiment. Run from synthesis/risk with CUDA."""
from world import World,ROOT,ALGS,H,t,np,gpu,Path,hashlib,D
import deadline,json,time
out=Path("hopper")
sources=[ROOT/f"hopper_{a}_{38100+j}_weights.npz" for a in ALGS for j in range(3)]
targets=deadline.motors
names=['action','velocity','static','fixed','random','flexible','never','all']
def lock():
    files=[Path(f) for f in ['hopper.md','hopper.py','world.py','deadline.py','innovation/review.md']]+sources+targets
    h={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in files}
    assert len(set(h.values()))==len(h)
    for i,a in enumerate(ALGS):
        assert [h[p.as_posix()] for p in sources[3*i:3*i+3]]==json.loads(Path(f'data/hopper_{a}.json').read_text())['motor']
    if not out.exists():
        out.mkdir()
        (out/'lock.json').write_text(json.dumps(h))
    assert json.loads((out/'lock.json').read_text())==h
def engine(k):
    return World('hopper',ALGS[k]) if k<3 else deadline.agent(k-3)
def seed(c,b,m):return 315910000+c*1000000+b*10000+m*100
def start(e,n,s,noise,arms=1):
    e.start(n,s)
    e.x=np.repeat(e.x,arms,axis=0)
    e.n=n*arms
    e.coin=t.zeros((H,3,e.n,1),device=D)
    e.p=t.zeros_like(e.coin)
    return np.random.default_rng(s+1).normal(0,noise,(H-1,3*n,3)).repeat(arms,axis=1)
def observe(e,j,eps):
    if j:e.x[:,-3:]+=eps[j-1]
    e.obs(j)
    assert e.k==5
    return e.o[:,:,:5],e.o[:,:,5:]
def free(q,prev,last,j):
    return t.cat([q,prev,(q-prev)/.008,last,t.full_like(q[:,:,:1],float(j==0))],-1)
def forecast(f,j):
    stage=t.eye(H,device=D)[j].expand(*f.shape[:-1],-1)
    return t.cat([f,f.abs(),stage],-1)
def move(e,j,q,v):
    e.o=t.cat([q,v],-1)
    d=t.ones_like(q[:,:,:1])
    a=e.act(e.o,d,5)
    r,b=e.transition(j,d)
    assert t.equal(d,b)
    return a,r.squeeze(-1)
def ridge(x,y):
    x=x.reshape(-1,x.shape[-1]).cpu().numpy().astype(float)
    y=y.reshape(len(x),-1).cpu().numpy().astype(float)
    z=(x-x.mean(0))/x.std(0).clip(1e-6)
    w=np.linalg.solve(z.T@z+len(z)*.001*np.eye(z.shape[1]),z.T@(y-y.mean(0)))/x.std(0).clip(1e-6)[:,None]
    return gpu(np.vstack([w,y.mean(0)-x.mean(0)@w]))
def linear(x,w):return x@w[:-1]+w[-1]
def imputers(f,lastv,model):
    return [linear(x,w).clamp(-10,10) for x,w in zip([f,t.cat([f,lastv],-1)],model)]
def training(e,n,s,noise,lag,models=None):
    eps=start(e,n,s,noise)
    # A disjoint substream for teacher decisions. No draw from the observation is used.
    rng=np.random.default_rng(np.random.SeedSequence([s,19]))
    decisions=gpu((rng.random((H,3,n,1))<.5).astype(float))
    rec=[]
    for j in range(H):
        q,v=observe(e,j,eps)
        if not j:prev=q;last=t.zeros_like(v[:,:,:3]);lastv=t.zeros_like(v)
        f=free(q,prev,last,j)
        if models is None:
            rec.append([f,lastv,v])
        else:
            a,b=imputers(f,lastv,models)
            if not lag:b=v
            def action(vel):return e.act(t.cat([q,vel],-1),t.ones_like(q[:,:,:1]),5)
            truth=action(v)
            def loss(z):
                return t.stack([(action(z)-truth).square().sum(-1),(z-v).square().sum(-1)],-1)
            if j>=lag:rec.append([prev_design if lag else forecast(f,j),loss(a)-loss(b)])
            prev_design=forecast(f,j)
        last,_=move(e,j,q,v*decisions[j])
        prev,lastv=q,v
    return [t.stack(arr,0) for arr in zip(*rec)]
def schedules(h):
    fixed=np.zeros((8,H),int)
    for k in range(4):
        i=round(k*(h-4)/3)
        fixed[k,i:i+4]=1
        fixed[k+4,(np.floor(np.arange(4)*h/4)+k).astype(int)]=1
    # At h=15, shift patterns have distinct rounded offsets.
    assert len(np.unique(fixed,axis=0))==8 and (fixed.sum(1)==4).all()
    counts=np.zeros_like(fixed)
    for i,k in enumerate([0,1,2,4,6,8,12,h]):
        counts[i,np.rint(np.linspace(0,h-1,k)).astype(int)]=1
    return np.concatenate([fixed,counts])
def bellman(scores):
    h=len(scores)
    v=np.zeros((h+1,5,2))
    threshold=np.zeros((h,5,2))
    for j in reversed(range(h)):
        for k in range(1,min(4,h-j)+1):
            if k==h-j:
                v[j,k]=scores[j].mean(0)+v[j+1,k-1]
            else:
                threshold[j,k]=v[j+1,k]-v[j+1,k-1]
                v[j,k]=np.maximum(v[j+1,k],scores[j]+v[j+1,k-1]).mean(0)
    return threshold
def fit(c,noise,lag):
    def sample(bank,n,model=None):
        rec=[]
        for b in range(3):
            e=engine(b)
            rec.append(training(e,n,seed(c,bank,b),noise,lag,model))
            e.close()
        return [t.cat(group,1) for group in zip(*rec)]
    f,p,v=sample(0,320)
    model=[ridge(f,v),ridge(t.cat([f,p],-1)[1:],v[1:])]
    x,target=sample(1,120,model)
    w=ridge(x,target)
    z=linear(x,w).cpu().numpy().reshape(H-lag,-1,2).astype(float)
    return model,w,z,bellman(z)
def rulebook(c,n,b,z,which):
    h=len(z)
    fixed=schedules(h)
    if which is None:return np.broadcast_to(fixed,(3,n,16,H)).copy()
    masks=np.zeros((3,n,len(names),H),int)
    masks[:,:,2,np.argsort(-z[...,0].mean(1),kind='stable')[:4]]=1
    masks[:,:,3]=fixed[which[0]]
    masks[:,:,5]=fixed[8+which[1]]
    masks[:,:,7]=fixed[-1]
    r=np.random.default_rng(seed(c,3,b)+2).random((3,n,h)).argsort(-1)[...,:4]
    np.put_along_axis(masks[:,:,4],r,1,axis=-1)
    return masks
def evaluate(c,b,noise,lag,fitdata,which=None):
    model,w,z,cut=fitdata
    n=100 if which is None else 300
    e=engine(b)
    masks=rulebook(c,n,b,z,which)
    m=masks.shape[2]
    plan=gpu(masks.reshape(3,n*m,H))
    threshold=gpu(cut)
    eps=start(e,n,seed(c,2 if which is None else 3,b),noise,m)
    actions=[];rewards=[];scores=[]
    left=t.full((3,n,2),4,dtype=t.long,device=D)
    for j in range(H):
        q,v=observe(e,j,eps)
        if j==0:
            prev=q;last=t.zeros_like(v[:,:,:3]);lastv=t.zeros_like(v);ordered=t.zeros_like(q[:,:,:1])
        f=free(q,prev,last,j)
        order=plan[:,:,j].contiguous().reshape(3,n,m)
        if which is not None and j<H-lag:
            pred=linear(forecast(f.reshape(3,n,m,-1)[:,:,:2],j),w)
            own=t.stack([pred[:,:,0,0],pred[:,:,1,1]],-1)
            scores.append(own)
            bound=threshold[j,left,t.arange(2,device=D)]
            buy=((left>0)&((left==H-lag-j)|(own>bound))).long()
            order[:,:,:2]=buy
            left-=buy
        actions.append(order)
        order=order.reshape(3,n*m,1)
        a,d=imputers(f,lastv,model)
        used=t.where(ordered.bool(),d,a) if lag else t.where(order.bool(),v,a)
        last,r=move(e,j,q,used)
        prev=q
        lastv=v*order
        ordered=order
        rewards.append(r.reshape(3,n,m))
    e.close()
    if which is not None:assert (left==0).all()
    return dict(orders=t.stack(actions,-1).cpu().numpy().astype('uint8'),utility=t.stack(rewards,-1).cpu().numpy(),scores=t.stack(scores,-1).cpu().numpy() if scores else np.empty(0))
def rank(d):
    r=d['utility'].sum(-1,dtype=float)-.055*d['orders'].sum(-1)
    return r.mean(1)+np.sort(r,axis=1)[:,:10].mean(1)
@t.no_grad()
def study():
    lock()
    for c in range(4):
        lag,noise=c//2,.20*(c%2)
        fitdata=fit(c,noise,lag)
        (u,d),w,z,cut=fitdata
        ranks=[]
        for b in range(3):
            val=evaluate(c,b,noise,lag,fitdata)
            ranks.append(rank(val))
            np.savez_compressed(out/f'val{c}{b}.npz',**val)
        choice=np.concatenate(ranks).mean(0).reshape(2,8).argmax(1)
        np.savez_compressed(out/f'model{c}.npz',free=u.cpu().numpy(),delayed=d.cpu().numpy(),w=w.cpu().numpy(),z=z,cut=cut,choice=choice)
        print('fit',c,choice,flush=True)
        for b in range(7):
            path=out/f'test{c}{b}.npz'
            if not path.exists():np.savez_compressed(path,**evaluate(c,b,noise,lag,fitdata,choice))
        print('complete',c,flush=True)
if __name__=='__main__':study()
