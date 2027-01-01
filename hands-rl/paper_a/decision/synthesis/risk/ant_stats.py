from pathlib import Path
import json,hashlib,csv
import numpy as np
from scipy.stats import t
from tail_audit import score,check_stream,check_budget
q=Path('antfresh')
for f in ('lock','evaluation'):
    for k,h in json.loads((q/(f+'.json')).read_text()).items():
        p=Path(k)
        assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h
z=np.load(q/'evaluation.npz')
standard=z['standard']
assert standard.shape==(3,32,2,3) and np.isfinite(standard).all()
assert ((standard[...,1]>0)&(standard[...,1]<=1000)).all()
std=[['seed','steps','training_seconds','full_return','masked_return','full_length','masked_length','contact_action_rms']]
for j in range(3):
    seed=48210+j
    w=np.load(q/f'motor{seed}.npz')
    assert w['steps']==600064 and w['seed']==seed and w['trace'][-1,0]==600064
    assert all(np.isfinite(w[k]).all() for k in w.files)
    r=standard[j].mean(0)
    std.append([seed,600064,w['trace'][-1,-1],*r[:,0],*r[:,1],np.sqrt(r[0,2])])
    print('standard',np.round(std[-1],5))
print('average',np.mean(std[1:],0))
p,n,act,x,y=[z[k] for k in ('pairs','n','act','bank','test')]
np.testing.assert_array_equal(p,np.load('jack/ant_ppo.npz')['pairs'])
assert x.shape==(4,3,14,2,60,3) and y.shape==(2,3,14,2,200,3)
for l in range(4):
    check_stream(x[l],2,141500000+l,p)
    for m in range(3):
        check_budget(x[l,m],p,n[l,m],z['stats'][l,m])
        for count in np.unique(n[l,m]):
            prefix=x[l,m,:,:,:count]
            gap=(score(prefix,1)+score(prefix,2)).sum(-1)
            decision=np.broadcast_to(gap[:,1]>gap[:,0],act[l,m].shape)
            ids=n[l,m]==count
            np.testing.assert_array_equal(decision[ids],act[l,m][ids])
for l in range(2):check_stream(y[l],2,141500010+l,p)
u=(score(y,1)+score(y,2))/2
stress=score(y,3)
gap=u[:,:,:,1]-u[:,:,:,0]
effects=(act[:,:,0:1]-act)[None,...,None]*gap[:,None,:,None,:,:]
observed=effects.mean((0,1,4))
names=['J30','uniform','variance','H20','J20','H30']
tests=[['reference','endpoint','estimate','lo','hi','drop_min','drop_max']]
cells=[['motor','reference','mean','tail','triple_mean','triple_tail','switches','helped','hurt','same_direction']]
for h in [5,1,2]:
    for label,r in zip(['mean','lower10'],observed[:,h].T):
        margin=t.ppf(1-.025/6,2)*r.std(ddof=1)/np.sqrt(3)
        drop=(r.sum()-r)/2
        tests.append([names[h],label,r.mean(),r.mean()-margin,r.mean()+margin,drop.min(),drop.max()])
        print(names[h],label,np.round(tests[-1][2:],6))
for h in range(1,6):
    for m in range(3):
        sw=act[:,m,0]-act[:,m,h]
        d=effects[:,:,m,h].sum(-1)
        g=d.mean(0)
        extra=(sw[...,None]*(stress[:,m,:,1]-stress[:,m,:,0]).mean(0)).mean((0,1))
        assert np.count_nonzero(sw)==np.count_nonzero(g)
        cells.append([48210+m,names[h],*observed[m,h],*extra,np.count_nonzero(sw),(g>0).sum(),(g<0).sum(),(d[0]*d[1]>0).sum()])
    print(names[h],observed[:,h].mean(0),np.sum([r[-4:] for r in cells[-3:]],0))
for name,rows in [('standard',std),('tests',tests),('cells',cells)]:
    with (q/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
