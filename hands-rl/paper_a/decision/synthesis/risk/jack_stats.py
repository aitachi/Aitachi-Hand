from pathlib import Path
import numpy as np,hashlib,csv,json
from scipy.stats import t
from tail_audit import score, check_budget, check_stream
q=Path('jack')
names=['J30','uniform','variance','H20','J20','H30']
for key,digest in json.loads((q/'lock.json').read_text()).items():
    p=Path(key)
    assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==digest
diagnostics=[['task','algorithm','motor','k','empirical','H','J']]
tests=[['task','algorithm','reference','endpoint','estimate','lo','hi','wins']]
rows=[['task','algorithm','motor','block','k','method','n','choose','mean_change','tail_change','regret','stress_regret']]
for i,task in enumerate(['hopper','walker','ant']):
    for j,alg in enumerate(['ppo','sac','td3']):
        z=np.load(q/(task+'_'+alg+'.npz'))
        seed=124900000+100000*i+10000*j
        assert seed==z['seed']
        bank,p,n,act,y=[z[k] for k in ['bank','pairs','n','act','test']]
        assert bank.shape==(4,3,len(p),2,60,3) and y.shape==(3,len(p),2,300,3)
        check_stream(y,i,seed+10,p)
        for b in range(4):
            check_stream(bank[b],i,seed+b,p)
            for m in range(3):
                check_budget(bank[b,m],p,n[b,m],z['stats'][b,m])
                for count in np.unique(n[b,m]):
                    x=bank[b,m,:,:,:count]
                    gap=(score(x,1)+score(x,2)).sum(-1)
                    expected=np.broadcast_to(gap[:,1]>gap[:,0],act[b,m].shape)
                    mask=n[b,m]==count
                    np.testing.assert_array_equal(expected[mask],act[b,m][mask])
        u=(score(y,1)+score(y,2))/2
        gap=u[:,:,1]-u[:,:,0]
        triple=score(y,3).sum(-1)
        delta=(act-act[:,:,1:2])[...,None]*gap[None,:,None]
        for h in [1,2,3]:
            d=(delta[:,:,0]-delta[:,:,h]).mean((0,2))
            if h==1:print(task,alg,d.mean(0).round(6),np.count_nonzero(act[:,:,0]!=act[:,:,1]))
            for name,x in zip(['mean','lower10'],d.T):
                w=t.ppf(1-.025/54,2)*x.std(ddof=1)/np.sqrt(3)
                tests.append([task,alg,names[h],name,x.mean(),x.mean()-w,x.mean()+w,int(sum(x>0))])
        for m,k in np.ndindex(3,len(p)):
            a=z['stats'][:,m,k]
            diagnostics.append([task,alg,38100+m,int(p[k,0]),a[:,0].var(ddof=1),*(a[:,1:]**2/20).mean(0)])
        for b,m,h,k in np.ndindex(act.shape):
            a=act[b,m,h,k]
            v=u[m,k].sum(-1)
            w=triple[m,k]
            rows.append([task,alg,38100+m,b,int(p[k,0]),names[h],n[b,m,h,k],a,*delta[b,m,h,k],v.max()-v[a],w.max()-w[a]])
for f,data in [('pairs',rows),('tests',tests),('diagnostics',diagnostics)]:
    with (q/(f+'.csv')).open('w',newline='') as stream:csv.writer(stream,lineterminator='\n').writerows(data)
print('bounds',sum(r[5]>0 for r in tests[1:]),sum(r[6]<0 for r in tests[1:]))
for h in names:
    a=np.array([r[6:] for r in rows[1:] if r[5]==h])
    print(h,a[:,2:].mean(0).round(6),np.count_nonzero(a[:,4]),sum(a[:,2:4].sum(-1)>0),sum(a[:,2:4].sum(-1)<0))

a=np.array([r[4:] for r in diagnostics[1:]])
print('variance diagnostic empirical,H,J',a.mean(0),np.median(a,0))
print('abs discrepancy mean and median',abs(a[:,1:]-a[:,:1]).mean(0),np.median(abs(a[:,1:]-a[:,:1]),0))
