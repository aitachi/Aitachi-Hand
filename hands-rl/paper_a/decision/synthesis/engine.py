"""Reuse the pinned A165 training loop. Independent weight slices, paired environments."""
import torch as t, numpy as np, json, hashlib,time,sys,math,copy
from pathlib import Path
source=Path('../joint/train.py').read_text()
assert hashlib.sha256(source.encode()).hexdigest()==Path('../joint/r20/source.txt').read_text()
def prepare(groups,draws,seed,updates,custom=None,alg='sac',H=4):
    s=source[source.index('S = cfg.get'):source.index('for ai, alg')]
    s=s.replace('S * 4','S * G').replace('.repeat(4,','.repeat(G,').replace('                            4, 1, 1','                            G, 1, 1')
    s=s.replace('H = 4','H = horizon').replace('B = 1024','B = 4096 // H')
    s=s[:s.index('treat = arms')]+'''treat = arms([g[1] for g in groups])
lr = arms([g[2] for g in groups])
alpha = arms([g[0] for g in groups])
'''+s[s.index('class Net'):]
    s=s.replace('0.04 * entropy','alpha * entropy').replace('range(4):','range(updates):').replace('price = 0.09 + 0.28 * uni(n)','price = 0.09 + 0.28 * uni(n)\n        if fixed is not None: price.fill_(fixed)')
    if custom: s=custom(s)
    t.manual_seed(seed)
    g=dict(t=t,math=math,cfg=dict(seeds=draws,aux=.5,guard=3,blend=.4,cap=4,risk=0,cut=1,robust=.2,lag=.25),G=len(groups),groups=groups,updates=updates,horizon=H,alg=alg,D="cuda",fixed=None)
    exec(s,g)
    return g
def train(g,seed,out):
    start=time.time()
    code=source[source.index('    pi = Net(F)'):source.index('    t.cuda.synchronize()')]
    import textwrap
    code=textwrap.dedent(code).replace('    data, y, c =','    t.manual_seed(seed+1+i)\n    data, y, c =')
    assert 'manual_seed' in code
    g.update(seed=seed,copy=copy)
    exec(code,g)
    t.cuda.synchronize()
    meta=dict(seed=seed,trace=g['trace'],steps=g['B']*g['H']*g['N'],updates=g['op'].i,seconds=time.time()-start)
    print(out,meta['seconds'],meta['updates'],flush=True)
    Path(out+'.json').write_text(json.dumps(meta))
    t.save(g['pi'].state_dict(),out+'.pt')
def evaluate(g,task,rule,seed,n):
    t.manual_seed(seed)
    _,y,c=g['rollout'](n,task,rule)
    return g['stats'](y,c).cpu().numpy().reshape(g['G'],g['S'],3)
def lock(folder,files):
    p=Path(folder)
    p.mkdir()
    (p/'lock.json').write_text(json.dumps({f:hashlib.sha256(Path(f).read_text().encode()).hexdigest() for f in files}))
    print(t.cuda.get_device_name(),t.__version__,flush=True)
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=True
