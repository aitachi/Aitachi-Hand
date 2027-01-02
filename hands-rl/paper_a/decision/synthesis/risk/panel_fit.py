"""Two-stage calibration on the pilot and confirmation banks only."""
from pathlib import Path
import json, hashlib
import numpy as np

root = Path("panel")
names = ("confirm","flat","grid","never","dynamic","pilot","dense")
prices = (.055,.005,.165)
cases = [(0,0,"primary"),(1,0,"frozen"),(1,1,"reselect"),(2,0,"frozen"),(2,2,"reselect")]
sparse = np.array([1,5,9,13])

def read(lag,b,f):
    with np.load(root/f"bank{lag}{b}.npz") as data:
        assert data["seed"]==364510000+lag*1000000+b*10000 and data["pre_error"]<=1e-6
        q,a,y = (data[k][f].astype(float) for k in ("q","a","utility"))
        arm = data["arm"]
    assert y.shape==({1:240,2:480,3:200,4:200}[b],len(arm),16)
    assert np.array_equal(arm, np.r_[0,sparse] if b==2 else np.arange(17-lag))
    for j,k in enumerate(arm[1:],1):
        np.testing.assert_array_equal(y[:,j,:k-1+lag],y[:,0,:k-1+lag])
    prev = np.concatenate([q[:,:1],q[:,:-1]],axis=1)
    last = np.concatenate([a[:,:1]*0,a[:,:-1]],axis=1)
    u = np.concatenate([q,prev,(q-prev)/.05,last],axis=2)
    x = np.concatenate([u,abs(u)],axis=2)[:,:16-lag]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    with np.load(f"antstop/fit{lag}{f}.npz") as src:
        w = src["w"]
        thresholds = src["levels"][np.arange(4)*(16-lag)//4]
    scores = np.einsum("tf,ntf->nt",w[:,:-1],x,optimize=False)+w[:,-1]
    out = np.full((len(x),17-lag),np.nan)
    out[:,arm] = y.sum(-1)
    return out,scores,thresholds

def menu(scores,thresholds,dense=False):
    times = np.arange(1,scores.shape[1]+1) if dense else sparse
    hit = scores[:,times-1,None]>thresholds
    first = np.where(hit.any(1),times[hit.argmax(1)],0)
    return np.column_stack([np.zeros(len(first),int),np.tile(times,(len(first),1)),first])

def quality(r):
    # Exact lower 10% empirical mass even with fifteen observations.
    t = np.sort(r,axis=0)
    w = np.clip(len(r)/10-np.arange(len(r)),0,1)
    tail = w@t / w.sum()
    return np.minimum((r-r[:,:1]).mean(0),tail-tail[0])

def values(y,idx,c):
    v = np.take_along_axis(y,idx,axis=1)-c*(idx>0)
    assert np.isfinite(v).all()
    return v

def calibrate(lag,f):
    y,z,t = read(lag,1,f)
    a = menu(z,t)
    dense = menu(z,t,True)
    v,k,_ = read(lag,2,f)
    d = menu(k,t)
    out = {x:np.zeros((3,len(names),24),int) for x in ("nominee","choice","bills")}
    for p,c in enumerate(prices):
        for j in range(24):
            pilot = slice(j*10,j*10+10)
            second = slice(j*20,j*20+20)
            extra = slice(j*20,j*20+5)
            r = values(y[pilot],a[pilot],c)
            s = quality(r)
            for h,name in enumerate(names):
                if name=="never":continue
                if name=="dense":
                    winner = quality(values(y[pilot],dense[pilot],c)).argmax()
                    cost = 10*(16-lag)
                elif name=="flat":
                    winner = quality(np.vstack([r,values(v[extra],d[extra],c)])).argmax()
                    cost = 60
                else:
                    subset = {"grid":[0,1,2,3,4],"dynamic":[0,5,6,7,8]}.get(name,range(9))
                    winner = subset[s[list(subset)].argmax()]
                    cost = 40
                out["nominee"][p,h,j] = winner
                if name in ("confirm","grid","dynamic") and winner:
                    orders = d[second][:,[0,winner]]
                    cost += np.count_nonzero(orders)
                    if quality(values(v[second],orders,c))[1]<=0:
                        winner = 0
                out["choice"][p,h,j] = winner
                out["bills"][p,h,j] = cost
    assert np.all(out["bills"][:,:-1]<=60)
    return out

def manifest():
    ps = [Path("panel_fit.py"),root/"inputs.json",*sorted(root.glob("bank?[12].npz")),
          root/"fit0.npz",root/"fit1.npz"]
    assert len(ps)==8
    return {p.as_posix():hashlib.sha256(p.read_text(encoding="utf8").encode()
            if p.suffix==".py" else p.read_bytes()).hexdigest() for p in ps}

def verify():
    assert json.loads((root/"locked.json").read_text())==manifest()

if __name__=="__main__":
    assert not (root/"locked.json").exists() and not list(root.glob("bank?[34].npz"))
    for lag in [0,1]:
        motor = [calibrate(lag,f) for f in range(3)]
        result = {key:np.stack([r[key] for r in motor]) for key in motor[0]}
        np.savez_compressed(root/f"fit{lag}.npz",**result)
        print(lag,(result["choice"][:,0]!=0).sum((0,2)),result["bills"][:,0].mean((0,2)))
    (root/"locked.json").write_text(json.dumps(manifest()))
    verify()
