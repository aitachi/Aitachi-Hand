"""Lock 30 source/calibration ledgers and six models before any test bank exists."""
import walker_fit as wf
from pathlib import Path
import json
import numpy as np

root = Path("antstop")
names = ["local", "source", "grid", "never", "sparse", "oldtail", "shuffle"]
# Second index specifies the price used to select on bank 2/3.
conditions = [(0, 0, "primary"), (1, 0, "frozen"), (1, 1, "reselect"),
              (2, 0, "frozen"), (2, 2, "reselect")]
prices = wf.prices
local = np.array([x not in ("never", "source") for x in names])

def raw(lag, b, k, i, fold):
    n = {1:80, 2:40, 3:60, 4:200, 5:200}[b]
    with np.load(root/f"bank{lag}{b}{k}{i}.npz") as d:
        assert int(d["seed"]) == 352410000 + lag*1000000 + b*100000 + k*10000 + i*100
        assert d["source_index"][fold] == (fold+k)%3 and (b < 3) == (k in (1,2))
        assert d["pre_error"] <= 1e-6
        q, a, y = (d[key][fold].astype(float) for key in ("q", "a", "utility"))
    prev = np.concatenate([q[:,:1], q[:,:-1]], axis=1)
    act = np.concatenate([a[:,:1]*0, a[:,:-1]], axis=1)
    x = np.concatenate([q, prev, (q-prev)/.05, act], axis=2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert x.shape == (n,16,47) and y.shape == (n,17-lag,16)
    for j in range(16-lag):
        np.testing.assert_array_equal(y[:,j+1,:j+lag], y[:,0,:j+lag])
    return np.concatenate([x,abs(x)],axis=2)[:,:16-lag], y.sum(2)

def source(lag,b,f):
    return tuple(np.stack(v) for v in zip(*(raw(lag,b,k,i,f) for k in [1,2] for i in range(3))))

def predict(w,x):
    return np.einsum("tf,...tf->...t", w[:,:-1], x, optimize=False) + w[:,-1]

def actions(z, thresholds):
    # Returns motor x path x rule. Zero is refusal. All decisions are stopping times.
    hit = z[...,None] > thresholds
    return np.concatenate([np.zeros((*z.shape[:-1],1),int),
                           np.where(hit.any(-2),hit.argmax(-2)+1,0)],axis=-1)

def criterion(y, idx, old=False):
    chosen = np.take_along_axis(y, idx, axis=-1)
    r = chosen[None] - prices[:,None,None,None]*(idx>0)
    diff = r-r[...,:1]
    n = y.shape[1]//10
    if old:
        tail = np.take_along_axis(diff,np.argsort(y[...,:1],axis=1,kind="stable")[None,:,:n],axis=2)
    else:
        t = np.sort(r,axis=2)[:,:,:n]
        tail = t-t[...,:1]
    return np.minimum(diff.mean(2).mean(1),tail.mean(2).mean(1))

def calibrate(lag,f):
    x,y = source(lag,1,f)
    # Use only .055 with direct-leverage correction. No fitting other price-specific gates.
    w = wf.fit(x,y,.05)[0,0]
    m = 16-lag
    levels = np.r_[0.,np.quantile(predict(w,x).max(-1),np.arange(1,m)/m)]
    x,y = source(lag,2,f)
    src = criterion(y, actions(predict(w,x), levels))
    choices = []
    for i in range(3):
        x,y = raw(lag,3,0,i,f)
        x,y = x[None],y[None]
        idx = actions(predict(w,x), levels)
        fixed = criterion(y,np.broadcast_to(np.arange(m+1),y.shape))
        sparse = fixed.copy()
        sparse[:,2::2] = -np.inf
        perm = np.random.default_rng(352990000+100*lag+i*3+f).permutation(60)
        scores = [criterion(y,idx),src,fixed,np.zeros_like(fixed),sparse,
                  criterion(y,idx,True),criterion(y[:,perm],idx)]
        choices.append(np.stack(scores,axis=1))
    quality = np.stack(choices)
    return dict(w=w,levels=levels,quality=quality,selection=quality.argmax(-1))

def files():
    return ([Path("antstop_fit.py"),root/"lock.json",root/"observer.npz"] +
            sorted(root.glob("bank?[123]*.npz")) + sorted(root.glob("fit??.npz")))

def manifest():
    assert len(files()) == 39
    return {p.as_posix():wf.digest(p) for p in files()}

def verify():
    assert json.loads((root/"fit_lock.json").read_text()) == manifest()

if __name__ == "__main__":
    assert not (root/"fit_lock.json").exists() and not list(root.glob("bank?[45]*"))
    for lag in range(2):
        for f in range(3):
            result = calibrate(lag,f)
            print(lag,f,result["selection"][:,0],flush=True)
            np.savez_compressed(root/f"fit{lag}{f}.npz",**result)
    (root/"fit_lock.json").write_text(json.dumps(manifest()))
    verify()
