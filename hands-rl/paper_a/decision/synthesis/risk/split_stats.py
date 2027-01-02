import csv,itertools
import numpy as np
from crossed_stats import parts,write,check_budget,check_stream,check_lock
from split import root,options,variance,pilot,matrices,score,TASKS,ALGS

def verify(z,i,j):
    x,y,p=z['bank'],z['test'],z['pairs']
    seed=173910000+10000*i+100*j
    assert z['seed']==seed
    for b,off,n in [(x,0,60),(y,10,120)]:
        assert b.shape==(4 if off else 6,3,len(p),2,n,3) and np.isfinite(b).all()
        for l,v in enumerate(b):
            check_stream(v,i,seed+l+off,p)
    for l,m in np.ndindex(6,3):
        a=x[l,m]
        n=z['n'][l,m]
        check_budget(a,p,n,z['stats'][l,m])
        for count in np.unique(n):
            v=a[:,:,:count]
            u=(score(v,1)+score(v,2)).sum(-1)
            mask=n==count
            np.testing.assert_array_equal(z['act'][l,m][mask],np.broadcast_to(u[:,1]>u[:,0],mask.shape)[mask])

def audit():
    check_lock(root)
    frozen=list(csv.reader((root/'pilot.csv').open()))
    for a,b in zip(frozen[1:],pilot()[1:],strict=True):
        assert a[:3]==b[:3]
        np.testing.assert_allclose(np.asarray(a[3:],float),b[3:],atol=1e-14)
    picks={tuple(r[:3]):list(map(int,r[-2:])) for r in frozen[1:]}
    rows=[['cell','reference','endpoint','mean','positive','negative','emp42','emp23','emp61','corrected42','corrected23','corrected61','forecast','additive','paired_reduction','additive_reduction','permutation_var','crossed_fraction']]
    paths=0
    for i,k in enumerate(TASKS):
        for j,a in enumerate(ALGS):
            cell=k+'_'+a
            z=np.load(root/(cell+'.npz'))
            verify(z,i,j)
            paths+=len(z['pairs'])*6*840
            for ref,ep,x in matrices(z['act'],z['test']):
                v,u=parts(x)
                em,cor=variance(v),variance(u)
                f,d=picks[cell,ref,ep]
                def gain(l):return 1-em[l]/em[0] if em[0] else np.nan
                y=x[:4,:4]
                vals=[y[np.arange(4),col].mean() for col in itertools.permutations(range(4))]
                np.testing.assert_allclose(np.mean(vals),y.mean(),atol=1e-14)
                a0,b0,h=parts(y)[0]
                np.testing.assert_allclose(np.var(vals),h/3,atol=1e-14)
                r=1-(a0+b0+h/4)/(a0+b0+h) if y.var() else np.nan
                rows.append([cell,ref,ep,x.mean(),(x>0).sum(),(x<0).sum(),*em,*cor,f,d,gain(f),gain(d),np.var(vals),r])
    print(paths)
    write(root/'results.csv',rows)
    agg=[['reference','endpoint','n','average','median','worst','wins','ties','losses','additive','fixed23','fixed61','corrected_improvements','corrected_losses','crossed_reduction']]
    for ref,ep in itertools.product(['uniform','H30','variance'],['mean','tail']):
        s=np.asarray([r[3:] for r in rows[1:] if r[1:3]==[ref,ep]])
        m=s[s[:,3]>0]
        g=m[:,11]
        c=s[:,6]-s[np.arange(len(s)),6+s[:,9].astype(int)]
        r=[ref,ep,len(g),g.mean(),np.median(g),g.min(),sum(g>0),sum(g==0),sum(g<0),m[:,12].mean(),*(1-m[:,4:6]/m[:,3,None]).mean(0),sum(c>0),sum(c<0),np.nanmean(s[:,-1])]
        print(*r)
        agg.append(r)
    write(root/'summary.csv',agg)
if __name__=='__main__':audit()
