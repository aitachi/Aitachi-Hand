from world import *
import os,sys,json,math,copy,time,textwrap
from pathlib import Path
os.chdir('..')
from importlib.util import spec_from_file_location,module_from_spec
s=spec_from_file_location('a168','engine.py');eng=module_from_spec(s);s.loader.exec_module(eng)
os.chdir('risk')
def digest(f):return hashlib.sha256(Path(f).read_text().encode()).hexdigest()
def make(alg,seed):
    g=eng.prepare([(.04,0.,.002)],3,seed,4,alg=alg,H=H)
    g['cfg']['aux']=0
    g['cfg']['blend']=0
    g['seed']=seed
    g['copy']=copy
    code=eng.source[eng.source.index('    pi = Net(F)'):eng.source.index('    trace = []')]
    exec(textwrap.dedent(code),g)
    return g
@t.no_grad()
def collect(e,g,seed):
    e.start(256,seed)
    data=[];history=[]
    for j in range(H):
        x=e.obs(j)
        if g['alg']=='td3':
            a=(g['act'](x,True)+.2*g['rand'](256)).clamp(-1,1);lp=0*a
        else:a,lp=g['act'](x)
        p=.5+.4*a
        r,d=e.transition(j,p)
        data.append((x,a,r,lp))
        history.append(t.cat([r,d,p,e.price],2))
    return data,t.stack(history,2)
def fit(task,alg,seed):
    dest=Path('data')/(task+'_'+alg)
    if dest.with_suffix('.json').exists():return
    g=make(alg,seed)
    e=World(task,alg)
    start=time.time()
    rec=[]
    for i in range(147):
        t.manual_seed(seed+i+1)
        batch,record=collect(e,g,seed+1000+i)
        g['optimize'](batch,i)
        rec.append(record)
        if i%25==0 or i==146:
            print(task,alg,i+1,round(time.time()-start,2),record[:,:,:,0].sum(2).mean().item(),flush=True)
    e.close()
    z=t.cat(rec[67:],1)
    assert t.isfinite(z).all()
    # Static episode losses. Quantile estimated on the first 16 batches of the final 80.
    ret,d,p,c=z.unbind(3)
    loss=-ret.sum(2,True)
    eta=t.quantile(loss[:,:4096],.90,dim=1,keepdim=True)
    # Exact inverse propensity score using counterfactual current price set to zero.
    # Benefit is in loss units before charging the current fee, with all later fees included.
    l0=loss-c*d
    score=(p-d)/(p*(1-p))
    def estimate(x):
        return (score*(x-x[:,:4096].mean(1,True)))[:,4096:].mean(1)
    neutral=estimate(l0)
    excess=estimate((l0-eta).relu())*10
    # P(tail | receipt, current fee zero) and an upper envelope for the extra hinge cost.
    risk=(d/p*(l0>=eta)).float()[:,4096:].mean(1)
    levels=t.linspace(0,.54,55,device=D)
    out=[]
    for price in levels:
        added=((l0+price-eta).relu()-(l0-eta).relu())
        out.append((d/p*added)[:,4096:].mean(1)*10)
    curve=t.stack(out,2)
    np.savez_compressed(str(dest)+'.npz',neutral=neutral.cpu(),tail=excess.cpu(),charge=curve.cpu(),freq=risk.cpu(),eta=eta.cpu(),trace=t.stack([r[:,:,:,0].sum(2).mean(1) for r in rec]).cpu())
    t.save(g['pi'].state_dict(),str(dest)+'.pt')
    dest.with_suffix('.json').write_text(json.dumps(dict(seed=seed,steps=602112,batches=147,seconds=time.time()-start,updates=g['op'].i,motor=e.hashes)))
if __name__=='__main__':
    files=['world.py','train.py','plan.md','../engine.py','../../joint/train.py']
    lock={f:digest(f) for f in files}
    if Path('data').exists():assert lock==json.loads(Path('data/lock.json').read_text())
    else:
        Path('data').mkdir()
        Path('data/lock.json').write_text(json.dumps(lock))
    for j,k in enumerate(TASKS):
        for i,a in enumerate(ALGS):
            fit(k,a,33100000+100000*j+10000*i)

