import world,json,hashlib
from world import *
from pathlib import Path
q=Path('deadline')
motors=[Path('../../../dva/repeat')/f'plain_hopper_ppo_{m}_weights.npz' for m in range(38110,38122)]
table=Path('data/hopper_ppo.npz')
def hashes():
    return {p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in motors+[table,Path('deadline.py'),Path('deadline.md'),Path('world.py')]}

def agent(b):
    e=World('hopper','ppo')
    paths=motors[3*b:3*b+3]
    weights=[np.load(f) for f in paths]
    def stack(k):
        return gpu(np.stack([w[k] for w in weights]))[:,None,:]
    mu,std=stack('mean'),(stack('var')+1e-8).sqrt()
    funcs=[]
    for key in ('mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net'):
        funcs.append((stack(key+'.weight').squeeze(1).transpose(1,2),stack(key+'.bias')))
    def act(x,d,k):
        y=((x-mu)/std).clamp(-10,10)
        y[:,:,k:]*=d
        for j,(w,bias) in enumerate(funcs):
            y=y@w+bias
            if j<2:y=y.tanh()
        return y.clamp(-1,1)
    e.act=act
    return e

@t.no_grad()
def run(e,n,seed,scale,picks=None):
    e.start(n,seed)
    z=np.load(table)
    val=gpu((z['neutral']+z['tail']).mean(0))
    charge=gpu(z['charge'].mean(0))
    if picks is None:
        rules=t.arange(48,device=D).repeat(3,1)
    else:
        rules=t.as_tensor(np.column_stack([picks[:,0],16+picks[:,1],32+picks[:,2],np.zeros(3,int),np.full(3,15),picks[:,0]]),device=D)
    m=rules.shape[1]
    e.n=m*n
    e.x=np.repeat(e.x,m,axis=0)
    e.coin=e.coin.repeat_interleave(m,2)
    e.p=e.p.repeat_interleave(m,2)
    rule=rules[:,None,:].expand(-1,n,-1).reshape(3,-1)
    last=t.zeros_like(rule,dtype=t.bool)
    if picks is not None:last[:,m-1::m]=True
    out=t.zeros((3,n*m,4),device=D,dtype=t.float64)
    grant=t.zeros((3,n*m,1),device=D)
    for j in range(H):
        e.obs(j,scale)
        c=e.price.squeeze(2)
        h=(j-rule)%16
        i=(100*c).long().clamp(max=53)
        f=100*c-i
        active=val[h]>c+(1-f)*charge[h,i]+f*charge[h,i+1]
        active=t.where(rule<16,active,t.where(rule<32,j<rule-16,c<=(rule-32)*(.18/15)))
        if j==15:active=active&last
        order=(e.coin[j]<(.1+.8*active.float()).unsqueeze(-1)).float()
        now=e.o[:,:,e.k:].clone()
        if j:e.o[:,:,e.k:]=prev
        prev=now
        # Motor takes previous grant. Restore the default charge and bill the current order.
        r,d=e.transition(j,grant)
        assert t.equal(d,grant)
        physical=r.double()+(d*e.price).double()
        cost=order*e.price
        out+=t.cat([physical-cost,cost,order,physical],2)
        grant=order
    y=out.view(3,n,m,4).transpose(1,2).cpu().numpy()
    assert np.isfinite(y).all()
    if picks is not None:
        np.testing.assert_array_equal(y[:,0,:,3],y[:,5,:,3])
        assert (y[:,0,:,0]>=y[:,5,:,0]).all()
    return y

if __name__=='__main__':
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(hashes()))
    assert json.loads((q/'lock.json').read_text())==hashes()
    for b in range(4):
        fn=q/f'b{b}.npz'
        if fn.exists():continue
        e=agent(b)
        seed=71400000+1000*b
        v=run(e,100,seed,1)
        x=v[...,0]
        picks=(x.mean(-1)+np.sort(x,axis=-1)[...,:10].mean(-1)).reshape(3,3,16).argmax(2)
        y=np.stack([run(e,500,seed+s,s,picks) for s in (1,2,3)])
        np.savez_compressed(fn,val=v,picks=picks,y=y,seed=seed)
        e.close()
        print(b,picks,flush=True)
