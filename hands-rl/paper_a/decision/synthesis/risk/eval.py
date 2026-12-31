from train import *
NAMES=['neural','mean','risk','rule']
@t.no_grad()
def rollout(e,g,z,n,seed,scale,selected=None):
    e.start(n,seed)
    risk=gpu(z['tail'])
    mean=gpu(z['neutral'])
    curve=gpu(z['charge'])
    nper=n//4
    # repeat exactly the same physical states and random streams across methods
    e.x=np.repeat(e.x.reshape(3,n,-1)[:,:nper,None,:],4,axis=2).reshape(3*n,-1).copy()
    def same(x):return x[:,:,:nper].repeat_interleave(4,dim=2)
    e.p=same(e.p);e.coin=same(e.coin)
    ids=t.arange(4,device=D).repeat(nper).view(1,n,1)
    sums=0
    for j in range(H):
        state=e.obs(j,scale)
        c=e.price
        rule=ids if selected is None else selected
        ref=t.where(rule==3,c<.095,(rule==1)|((rule==2)&(j<8))).float()
        if selected is None:u=ref
        else:
            raw=(g['act'](state,True)+1)/2
            lo=(100*c).floor().long().clamp(0,53)
            f=100*c-lo
            def at(k):return curve[:,j].gather(1,k.squeeze(-1))[:,:,None]
            cost=at(lo)*(1-f)+at(lo+1)*f
            gap=mean[:,j,None,None]-c
            hit=gap+t.where(ids==2,risk[:,j,None,None]-cost,0)>0
            u=t.where(ids==3,ref,t.where(ids==0,raw,.25*raw+.75*hit.float()))
        p=.1+.8*u
        r,d=e.transition(j,p)
        sums=sums+t.cat([r,c*d,d,p],2)
    return sums.view(3,nper,4,4).permute(0,2,1,3).cpu().numpy()
def metrics(a):
    r=a[...,0].astype(float)
    return .5*r.mean(-1)+.5*np.sort(r,axis=-1)[...,:r.shape[-1]//10].mean(-1)
def evaluate(task,alg):
    name=task+'_'+alg
    p=Path('data')/name
    assert p.with_suffix('.json').exists()
    if Path('tests/'+name+'.npz').exists():return
    meta=json.loads(p.with_suffix('.json').read_text())
    g=make(alg,meta['seed'])
    g['pi'].load_state_dict(t.load(p.with_suffix('.pt'),weights_only=True))
    e=World(task,alg)
    assert meta['motor']==e.hashes
    seed=50100000+100000*TASKS.index(task)+10000*ALGS.index(alg)
    z=np.load(p.with_suffix('.npz'))
    val=rollout(e,g,z,800,seed,1)
    pick=metrics(val).argmax(1)
    selected=gpu(pick).view(3,1,1)
    results=np.stack([rollout(e,g,z,1600,seed+j,j,selected) for j in (1,2,3)])
    e.close()
    assert np.isfinite(results).all()
    np.savez_compressed('tests/'+name+'.npz',val=val,pick=pick,results=results,seed=seed)
    print('verified',name,pick,flush=True)
if __name__=='__main__':
    lock={k:digest(k) for k in ['world.py','train.py','evaluation.md','eval.py']}
    if not Path('tests').exists():
        Path('tests').mkdir()
        Path('tests/lock.json').write_text(json.dumps(lock))
    assert json.loads(Path('tests/lock.json').read_text())==lock
    for task in TASKS:
        for alg in ALGS:evaluate(task,alg)

