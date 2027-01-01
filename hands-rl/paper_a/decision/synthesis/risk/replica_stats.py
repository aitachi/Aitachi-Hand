"""Audit allocation, independently rescore paths and aggregate by paired training seed."""
from pathlib import Path
import json,csv,hashlib,itertools
import numpy as np
from scipy.stats import t
from tail_audit import score,check_stream,check_budget
q=Path('replica')
lock=json.loads((q/'lock.json').read_text())
for k,h in lock.items():
    p=Path(k)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h
    if k.endswith('_weights.npz'):
        info=np.load(k.replace('_weights.npz','.npz'))
        assert int(info['steps'])==600064
        assert int(info['loss_calls'])==(7032 if 'weighted_' in k else 0)
assert len({v for k,v in lock.items() if k.endswith('_weights.npz')})==24
names=['J30','uniform','variance','H20','J20','H30']
data=[['motor','variant','method','mean','tail','triple_mean','triple_tail','switches','better','worse','stream_agree']]
refs=[5,1,2]
tests=[['reference','metric','difference','lo','hi','positive','negative','ties','flip_p']]
blocks=[]
for b in range(4):
    variants=[]
    for label in ['plain','weighted']:
        z=np.load(q/f'{label}{b}.npz')
        seed=136000000+1000*b
        assert seed==z['seed']
        p,n,act,x,y=[z[k] for k in ('pairs','n','act','bank','test')]
        assert x.shape==(4,3,14,2,60,3) and y.shape==(2,3,14,2,200,3)
        np.testing.assert_array_equal(p,np.load('jack/hopper_ppo.npz')['pairs'])
        if label=='plain':match=(x[...,1:],y[...,1:])
        else:
            np.testing.assert_array_equal(match[0],x[...,1:])
            np.testing.assert_array_equal(match[1],y[...,1:])
        for l in range(4):
            check_stream(x[l],0,seed+l,p)
            for m in range(3):
                check_budget(x[l,m],p,n[l,m],z['stats'][l,m])
                for count in np.unique(n[l,m]):
                    prefix=x[l,m,:,:,:count]
                    gap=(score(prefix,1)+score(prefix,2)).sum(-1)
                    decision=np.broadcast_to(gap[:,1]>gap[:,0],act[l,m].shape)
                    ids=n[l,m]==count
                    np.testing.assert_array_equal(decision[ids],act[l,m][ids])
        for l in range(2):check_stream(y[l],0,seed+10+l,p)
        u=(score(y,1)+score(y,2))/2
        stress=score(y,3)
        gap=u[:,:,:,1]-u[:,:,:,0]
        effects=(act[:,:,0:1]-act)[None,...,None]*gap[:,None,:,None,:,:]
        observed=effects.mean((0,1,4))
        variants.append(observed)
        for m,h in np.ndindex(3,6):
            sw=act[:,m,0]-act[:,m,h]
            d=effects[:,:,m,h].sum(-1)
            g=d.mean(0)
            extra=(sw[...,None]*(stress[:,m,:,1]-stress[:,m,:,0]).mean(0)).mean((0,1))
            change=np.count_nonzero(sw)
            if change:
                np.testing.assert_allclose(observed[m,h],change/sw.size*effects[:,:,m,h][:,sw!=0].mean((0,1)),atol=1e-12)
            data.append([38110+b*3+m,label,names[h],*observed[m,h],*extra,change,(g>0).sum(),(g<0).sum(),(d[0]*d[1]>0).sum()])
    blocks.append(np.stack(variants))
a=np.concatenate(blocks,axis=1)
signs=np.array(list(itertools.product((-1,1),repeat=12)))
for name,r in [(names[j],a.mean(0)[:,j]) for j in refs]+[('weighted_minus_plain_H30',a[1,:,5]-a[0,:,5])]:
    for metric,x in zip(['mean','lower10'],r.T):
        margin=t.ppf(1-.025/8,11)*x.std(ddof=1)/np.sqrt(12)
        ps=(np.abs(signs@x)>=abs(x.sum())-1e-12).mean()
        tests.append([name,metric,x.mean(),x.mean()-margin,x.mean()+margin,(x>0).sum(),(x<0).sum(),(x==0).sum(),ps])
        print(name,metric,np.round(tests[-1][2:],6))
for name in names[1:]:
    r=np.array([row[3:] for row in data[1:] if row[2]==name])
    print(name,r[:,:4].mean(0).round(6),r[:,4:].sum(0))
print('J30 minus H30 by variant',a[:,:,5].mean(1))
for filename,rows in [('tests',tests),('cells',data)]:
    with (q/f'{filename}.csv').open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
