"""Analyze frozen validation and evaluation ledgers. Run from risk."""
from pathlib import Path
from crossed_stats import write
from scipy.stats import t
import numpy as np
base=Path('branch')
labels=['pool','roots','neutral','neutral_roots','ipw0','ipw10','ipw25','ipw50','coarse','coarse_ext','fine','fine_ext']
cases=['nominal','double','fast','triple','late','primary']
def select(data):
    n=data.shape[1]//2
    data=data.astype(float).reshape(6,n,2,30,3)
    v=data[0]
    pick=(v[...,0]+.5*v[...,1]).argmax(1)
    a=data[1:,np.arange(n)[:,None],pick,np.arange(30),:]
    return np.concatenate([a,a[:3].mean(0,keepdims=True)]),pick
def report(folder,methods,refs,total=16):
    tests=[['task','reference','endpoint','estimate','lo','hi','wins','ties']]
    cells=[['task','regime','method','mean','tail','bill','second_options']]
    pairs=[['task','regime','method','draw','mean','tail','bill','option']]
    for k in ['pendulum','cart']:
        z=np.load(folder/(k+'.npz'))
        data=z['data']
        assert np.isfinite(data).all() and data.shape==(6,2*len(methods),30,3)
        if folder==base:
            for i,n in enumerate([8,16]):
                grid=z['grid'+str(n)].astype(float)
                rank=grid[...,0]+np.array([0.,.5])[:,None,None]*grid[...,1]
                np.testing.assert_array_equal(z['picks'][i],rank.argmax(1))
                a=16+4*i
                np.testing.assert_array_equal(data[:4,a:a+2],data[:4,a+2:a+4])
        x,pick=select(data)
        for i,name in enumerate(methods):
            for j,c in enumerate(cases):
                cells.append([k,c,name,*x[j,i].mean(0),pick[i].sum()])
                for l,v in enumerate(x[j,i]):
                    pairs.append([k,c,name,l,*v,pick[i,l]])
        for name in refs:
            for i,ep in enumerate(['mean','tail']):
                d=x[-1,0,:,i]-x[-1,methods.index(name),:,i]
                w=t.ppf(1-.025/total,29)*d.std(ddof=1)/np.sqrt(30)
                tests.append([k,name,ep,d.mean(),d.mean()-w,d.mean()+w,(d>0).sum(),(d==0).sum()])
                print(k,name,ep,np.round(tests[-1][3:6],6))
    assert len(tests)==total+1
    for f,r in [('cells',cells),('tests',tests),('pairs',pairs)]:write(folder/(f+'.csv'),r)
if __name__=='__main__':report(base,labels,['roots','neutral','ipw25','fine'])
