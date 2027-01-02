"""Crossing decision and test banks. Rows and columns, not cells, are independent draws."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
from tail_audit import check_stream,check_budget,score
q=Path('crossed')

def check_lock(folder):
    for f,h in json.loads((folder/'lock.json').read_text()).items():
        p=Path(f)
        assert hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest()==h,f

def write(path,rows):
    with path.open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)

def parts(a):
    m=a.mean((-2,-1),keepdims=True)
    row=a.mean(-1,keepdims=True)-m
    col=a.mean(-2,keepdims=True)-m
    h=a-m-row-col
    v=np.stack([np.mean(x*x,axis=(-2,-1)) for x in (row,col,h)],-1)
    np.testing.assert_allclose(v.sum(-1),a.var((-2,-1)),atol=1e-14)
    C,T=a.shape[-2:]
    inter=v[...,2]*C*T/((C-1)*(T-1))
    correct=np.stack([v[...,0]*C/(C-1)-inter/T,v[...,1]*T/(T-1)-inter/C,inter],-1)
    return v,correct

def load():
    check_lock(q)
    A=[];Y=[]
    p=np.load('jack/ant_ppo.npz')['pairs']
    for b in range(12):
        for name,off in [('cal',0),('test',100)]:
            z=np.load(q/f'{name}{b:02d}.npz')
            assert z['seed']==162610000+off+b
            np.testing.assert_array_equal(z['pairs'],p)
            x=z['x']
            assert x.shape==(3,14,2,200 if off else 60,3) and np.isfinite(x).all()
            check_stream(x,2,int(z['seed']),p)
            if off:Y.append(x);continue
            for m in range(3):
                check_budget(x[m],p,z['n'][m],z['stats'][m])
                for c in np.unique(z['n'][m]):
                    sample=x[m,:,:,:c]
                    u=(score(sample,1)+score(sample,2)).sum(-1)
                    mask=z['n'][m]==c
                    np.testing.assert_array_equal(np.broadcast_to(u[:,1]>u[:,0],mask.shape)[mask],z['act'][m][mask])
            A.append(z['act'])
    return np.stack(A),np.stack(Y)

def summarize(a,y):
    u=(score(y,1)+score(y,2))/2
    g=u[:,:,:,1]-u[:,:,:,0]
    rng=np.random.default_rng(162690000)
    ri,ci=rng.integers(0,12,size=(2,10000,12))
    intervals=[['reference','endpoint','estimate','lo','hi','m1','m2','m3']]
    rows=[['reference','endpoint','mean','positive','negative','zero','row','column','interaction','corrected_row','corrected_column','corrected_interaction','mean_p025','mean_p975','variance_diff_p025','variance_diff_p975']]
    grid=[['reference','endpoint','calibration','test','change']]
    for j,ref in [(1,'uniform'),(5,'H30'),(2,'variance')]:
        d=a[:,:,0]-a[:,:,j]
        prod=np.einsum('imk,jmke->ijme',d,g)/14
        np.testing.assert_allclose(prod,(d[:,None,:,:,None]*g[None]).mean(3),atol=1e-12)
        for h,key in enumerate(['mean','tail']):
            x=prod[:,:,:,h].mean(-1)
            seeds=prod[...,h].mean((0,1))
            half=t.ppf(1-.025/6,2)*seeds.std(ddof=1)/np.sqrt(3)
            intervals.append([ref,key,x.mean(),x.mean()-half,x.mean()+half,*seeds])
            v,w=parts(x)
            np.testing.assert_allclose(parts(x[::-1,::-1])[0],v,atol=1e-14)
            boot=x[ri[:,:,None],ci[:,None,:]]
            bv=parts(boot)[0]
            ci_m=np.quantile(boot.mean((1,2)),[.025,.975])
            ci_v=np.quantile(bv[:,1]-bv[:,0],[.025,.975])
            rows.append([ref,key,x.mean(),(x>0).sum(),(x<0).sum(),(x==0).sum(),*v,*w,*ci_m,*ci_v])
            for r,c in np.ndindex(12,12):grid.append([ref,key,r,c,x[r,c]])
            print(ref,key,'estimate, half',x.mean(),half,'shares',v/v.sum(),'signs',(x>0).sum(),(x<0).sum(),'bootstrap',ci_m,ci_v)
    write(q/'grid.csv',grid)
    write(q/'components.csv',rows)
    write(q/'tests.csv',intervals)
    return rows

if __name__=='__main__':summarize(*load())
