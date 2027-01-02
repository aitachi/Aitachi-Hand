"""Generate one fresh, locked Ant panel study. Run from synthesis/risk."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
import torch as t
from ant_eval import custom
from antstop import H, D, gpu, setup, move, free, predict

base = Path('panel')
weights = [Path(f'antfresh/motor{s}.npz') for s in range(48210,48213)]
source = Path('antstop')

def lock():
    paths = [Path(s) for s in ('panel.md','panel.py','world.py','ant_eval.py','antstop.py')]
    paths += weights + [source/'observer.npz'] + sorted(source.glob('fit??.npz'))
    assert len(paths)==15
    h = {p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz'
         else p.read_text(encoding='utf8').encode()).hexdigest() for p in paths}
    src = json.loads((source/'fit_lock.json').read_text())
    assert all(v==src[k] for k,v in h.items() if k.startswith('antstop/'))
    path = base/'inputs.json'
    if not base.exists():
        base.mkdir()
        path.write_text(json.dumps(h))
    assert json.loads(path.read_text())==h

def collect(lag,b,model,spoof=False):
    seed=364510000+lag*1000000+b*10000
    n={1:240,2:480,3:200,4:200}[b]
    ids=np.array([0,1,5,9,13]) if b==2 else np.arange(17-lag)
    m=len(ids)
    e=custom([np.load(p) for p in weights])
    assert e.m.nv==14 and e.m.nu==8 and e.env.dt==.05
    eps=setup(e,seed,n,m,.4 if b==4 else 0.)
    arm=t.tensor(ids,device=D)[None,None,:].expand(3,n,m).reshape(3,n*m,1)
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
        if spoof:v=t.where(paid,v,t.full_like(v,-9.375))
        if lag:
            estimate=predict(t.cat([f,lastv],-1),model[1])
            use=t.where((arm==j)&(arm>0),estimate,no)
        else:use=t.where(paid,v,no)
        last,r=move(e,j,q,use)
        q0=q.reshape(3,n,m,-1)
        cut=int(np.searchsorted(ids,j+1-lag).clip(1))
        if cut<m:err=t.maximum(err,(q0[:,:,cut:]-q0[:,:,:1]).abs().max())
        positions.append(q0[:,:,0])
        controls.append(last.reshape(3,n,m,-1)[:,:,0])
        rows.append(r.reshape(3,n,m))
        prev,lastv=q,t.where(paid,v,t.zeros_like(v))
    e.close()
    assert err.item()<=1e-6
    return dict(seed=seed,arm=ids,pre_error=err.item(),
                q=t.stack(positions,2).cpu().numpy(),a=t.stack(controls,2).cpu().numpy(),
                utility=t.stack(rows,3).cpu().numpy())

@t.no_grad()
def run(mode):
    lock()
    if mode!='calibrate':
        from panel_fit import verify
        verify()
    model=[gpu(x) for x in np.load(source/'observer.npz').values()]
    for lag in range(2):
        for b in {'calibrate':[1,2],'test':[3,4],'probe':[4]}[mode]:
            f=base/f'bank{lag}{b}.npz'
            if mode=='probe':
                d=collect(lag,b,model,True)
                with np.load(f) as z:
                    for k,v in d.items():np.testing.assert_array_equal(z[k],v)
            elif not f.exists():
                np.savez_compressed(f,**collect(lag,b,model))
            print(mode,f,flush=True)

if __name__=='__main__':
    run(sys.argv[1])
