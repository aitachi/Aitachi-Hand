"""Validation-frozen gates, conditional two-endpoint bootstrap. No fit on target."""
from walker_audit import readfit,slowstop
from walker_fit import *
import csv
def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
def endpoints(r):
    n=r.shape[-1]//10
    return np.stack([r.mean(-1),np.partition(r,n-1,axis=-1)[...,:n].mean(-1)],-1)
def trial(lag,b,i,f):
    d=readfit(lag,f)
    x,y=raw(lag,b,0,i,f)
    indices=np.zeros((3,7,len(y)),int)
    for p in range(3):
        for j in range(4):
            w=d['w'][p,d['selected'][p,j],j]
            indices[p,j]=slowstop(w,x[None])[0]
        indices[p,4]=d['full'][p]
        indices[p,5]=d['sparse'][p]
    k=stop(d['w'],x[None])
    for p in range(3):
        np.testing.assert_array_equal(k[p,d['selected'][p],np.arange(4),0],indices[p,:4])
    physical=y[np.arange(len(y)),indices]
    paid=indices>0
    netreturn=physical-prices[:,None,None]*paid
    assert not (indices>16-lag).any()
    ep=endpoints(netreturn)
    np.testing.assert_allclose(ep[...,0],physical.mean(-1)-prices[:,None]*paid.mean(-1),atol=1e-10)
    return netreturn,indices,physical,ep
def paired(r,c):
    # r=(motor,method,path); independently resample matched episode IDs within each motor.
    rng=np.random.default_rng(339910000+c)
    boot=np.zeros((20000,3,2))
    for m in r:
        for j in range(0,len(boot),500):
            idx=rng.integers(0,400,(500,400))
            v=endpoints(m[:,idx])
            boot[j:j+500]+=np.moveaxis(v[:1]-v[1:],0,1)/len(r)
    return np.quantile(boot,[.025/24,1-.025/24],axis=0)
def report():
    verify()
    tests=[['lag','sigma','reference','endpoint','difference','lower','upper','positive_motors','tied_motors']]
    cells=[['lag','sigma','price','algorithm','method','mean','tail','order_rate','physical','fee']]
    motors=[['lag','sigma','price','algorithm','seed','method','mean','tail','order_rate','physical','fee']]
    groups=['ppo','sac','td3']
    for c in range(4):
        lag=c//2;sig=.40*(c%2)
        y,idx,u,e=[np.stack(v) for v in zip(*(trial(lag,3+c%2,i,f) for i in range(3) for f in range(3)))]
        np.savez_compressed(root/f'choices{c}.npz',index=idx.astype('uint8'))
        lo,hi=paired(y[:,0][:,[0,1,4,6]],c)
        for a,j in enumerate([1,4,6]):
            for h,key in enumerate(['mean','tail']):
                d=e[:,0,0,h]-e[:,0,j,h]
                tests.append([lag,sig,names[j],key,d.mean(),lo[a,h],hi[a,h],(d>0).sum(),(d==0).sum()])
                print(c,names[j],key,np.round(tests[-1][4:7],6),flush=True)
        for p,cost in enumerate(prices):
            for j,label in enumerate(names):
                buy=(idx[:,p,j]>0).mean(-1)
                s=np.column_stack([e[:,p,j],buy,u[:,p,j].mean(-1),cost*buy])
                for a,row in enumerate(s):
                    motors.append([lag,sig,cost,groups[a//3],38100+a%3,label,*row])
                for a,key in enumerate(groups+['all']):
                    cells.append([lag,sig,cost,key,label,*(s if a==3 else s[3*a:3*a+3]).mean(0)])
    assert len(tests)==25
    for f,r in [('tests',tests),('motors',motors),('cells',cells)]:write(f,r)
if __name__=='__main__':report()
