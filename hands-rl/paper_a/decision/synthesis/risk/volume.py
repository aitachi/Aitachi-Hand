import deadline as base
from world import *
import json
q=Path('volume')
z=np.load(base.table)
benefit=(z['neutral']+z['tail']).mean(0)
fee=z['charge'].mean(0)
prices=np.linspace(.01,.18,171)
gains=np.array([np.mean(v-prices-np.interp(prices,np.arange(55)*.01,f)) for v,f in zip(benefit[:-1],fee[:-1])])
rank=np.r_[np.argsort(np.argsort(-gains)),15]

@t.no_grad()
def run(e,n,seed,s,p=None,guard=False):
    e.start(n,seed)
    if p is None:
        keys=np.tile(np.arange(64),(3,1))
    else:
        keys=p+np.arange(4)*16
        if not guard:
            keys=np.column_stack([keys,16+p[:,0],p[:,1],np.full(3,6),np.full(3,22)])
    m=keys.shape[1]
    e.x=np.repeat(e.x,m,axis=0)
    e.n=n*m
    key=t.as_tensor(keys,device=D)[:,None,:].expand(-1,n,-1).reshape(3,-1)
    idx=key%16
    family=key//16
    def streams(x):
        return t.stack([t.where((family==0)[:,:,None],x[rank[j]].repeat_interleave(m,1),x[j].repeat_interleave(m,1)) for j in range(16)])
    e.coin=streams(e.coin)
    e.p=streams(e.p)
    gain=gpu(benefit)
    curve=gpu(fee)
    out=t.zeros((3,n*m,4),device=D,dtype=t.float64)
    grant=t.zeros((3,n*m,1),device=D)
    for j in range(16):
        e.obs(j,s)
        c=e.price[:,:,0]
        h=(j-idx)%16
        i=(100*c).long().clamp(max=53)
        f=100*c-i
        rotate=gain[h]>c+(1-f)*curve[h,i]+f*curve[h,i+1]
        high=t.where(family==0,rank[j]<idx,t.where(family==1,j<idx,t.where(family==2,rotate,c<=idx*.012)))
        order=(e.coin[j]<(.1+.8*(high & (j<15)).float()).unsqueeze(-1)).float()
        now=e.o[:,:,e.k:].clone()
        if j:e.o[:,:,e.k:]=prev
        prev=now
        r,d=e.transition(j,grant)
        assert t.equal(d,grant)
        phys=r.double()+(d*e.price).double()
        cost=order*e.price
        out+=t.cat([phys-cost,cost,order,phys],2)
        grant=order
    y=out.view(3,n,m,4).transpose(1,2).cpu().numpy()
    assert np.isfinite(y).all()
    if p is None:np.testing.assert_array_equal(y[:,:16,:,1:3],y[:,16:32,:,1:3])
    elif not guard:np.testing.assert_array_equal(y[:,[0,1,6],:,1:3],y[:,[4,5,7],:,1:3])
    return y

if __name__=='__main__':
    lock=base.hashes()
    for f in ['volume.md','volume.py']:
        lock[f]=hashlib.sha256(Path(f).read_text(encoding='utf8').encode()).hexdigest()
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(lock))
    assert json.loads((q/'lock.json').read_text())==lock
    for b in range(4):
        out=q/f'b{b}.npz'
        if out.exists():continue
        e=base.agent(b)
        seed=81500000+1000*b
        val=run(e,100,seed,1)
        r=val[...,0]
        p=(r.mean(-1)+np.sort(r,axis=-1)[...,:10].mean(-1)).reshape(3,4,16).argmax(-1)
        check=np.stack([run(e,400,seed+s,s,p,True) for s in [1,2]])
        r=check[...,0]
        a=np.stack((r.mean(-1),np.sort(r,axis=-1)[...,:40].mean(-1)),-1)
        accept=(a>a[:,:,1:2]).all((0,3))
        test=np.stack([run(e,500,seed+10+s,s,p) for s in [1,2,3]])
        e.close()
        np.savez_compressed(out,seed=seed,rank=rank,val=val,p=p,check=check,accept=accept,test=test)
        print(b,p,accept,flush=True)
