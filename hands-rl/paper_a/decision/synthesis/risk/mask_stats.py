from pathlib import Path
import json,hashlib,csv
import numpy as np
from scipy.stats import t
from tail_audit import score,check_stream,check_budget
q=Path('antmask')
for name in ['lock','evaluation']:
    for k,h in json.loads((q/(name+'.json')).read_text()).items():
        p=Path(k)
        assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h
tests=[['contrast','metric','change','lo','hi','wins']]
def contrast(label,d):
    for name,r in zip(['mean','lower10'],d.T):
        assert r.shape==(3,)
        margin=t.ppf(1-.025/14,2)*r.std(ddof=1)/np.sqrt(3)
        tests.append([label,name,r.mean(),r.mean()-margin,r.mean()+margin,int(sum(r>0))])
        print(label,name,np.round(tests[-1][2:],6))
std=[['seed','condition','mean','tail','median','length','time_limit','action_rms']]
labels=['full','full_mask','mask_mask','full_lag','mask_lag']
allr=[]
for j in range(3):
    s=48210+j
    w=np.load(q/f'motor{s}.npz')
    assert w['steps']==600064 and w['seed']==s and w['trace'][-1,0]==600064
    assert all(np.isfinite(w[k]).all() for k in w.files)
    assert not w['mean'][27:].any() and np.max(w['var'][27:])<1e-8
    a=np.load(q/f'standard{j}.npz')['result']
    assert a.shape==(100,5,4) and np.isfinite(a).all()
    assert np.all((a[...,1]==1000)|(a[...,3]==1))
    r=a[...,0]
    summary=[]
    for i,h in enumerate(labels):
        tail=np.sort(r[:,i])[:10].mean()
        row=[s,h,r[:,i].mean(),tail,np.median(r[:,i]),a[:,i,1].mean(),int(sum(a[:,i,1]==1000)),np.sqrt(a[:,i,2].mean())]
        std.append(row)
        summary.append(row[2:])
    allr.append(summary)
a=np.array(allr)
print('means across seeds',np.round(a.mean(0),4))
print('per seed mean/tail',np.round(a[:,:,:2],3))
contrast('standard_mask_training',a[:,2,:2]-a[:,1,:2])
cells=[['family','motor','reference','mean','tail','stress_mean','stress_tail','changes']]
effects=[]
for family in ['antfresh','antmask']:
    z=np.load(q/(family+'_paid.npz'))
    p,n,act,x,y=[z[k] for k in ('pairs','n','act','bank','test')]
    np.testing.assert_array_equal(p,np.load('jack/ant_ppo.npz')['pairs'])
    assert x.shape==(4,3,14,2,60,3) and y.shape==(2,3,14,2,200,3)
    for l in range(4):
        check_stream(x[l],2,151500000+l,p)
        for m in range(3):
            check_budget(x[l,m],p,n[l,m],z['stats'][l,m])
            for count in np.unique(n[l,m]):
                v=x[l,m,:,:,:count]
                gap=(score(v,1)+score(v,2)).sum(-1)
                decision=np.broadcast_to(gap[:,1]>gap[:,0],act[l,m].shape)
                ids=n[l,m]==count
                np.testing.assert_array_equal(decision[ids],act[l,m][ids])
    for l in range(2):check_stream(y[l],2,151500010+l,p)
    u=(score(y,1)+score(y,2))/2
    stress=score(y,3)
    def diff(u):
        gap=u[:,:,:,1]-u[:,:,:,0]
        return ((act[:,:,0:1]-act)[None,...,None]*gap[:,None,:,None,:,:]).mean((0,1,4))
    vals=diff(u)
    effects.append(vals)
    for h,name in enumerate(['J30','uniform','variance','H20','J20','H30']):
        if h in (1,5):contrast(family+'_vs_'+name,vals[:,h])
        for m in range(3):
            cells.append([family,48210+m,name,*vals[m,h],*diff(stress)[m,h],np.count_nonzero(act[:,m,0]!=act[:,m,h])])
for h,name in [(1,'uniform'),(5,'H30')]:contrast('interaction_'+name,effects[1][:,h]-effects[0][:,h])
assert len(tests)==15
for name,rows in [('standard',std),('tests',tests),('cells',cells)]:
    with (q/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
