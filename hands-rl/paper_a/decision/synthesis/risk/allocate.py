import math
import numpy as np
names=['evsi','uniform','variance','source','no_tail_variance','pilot','full']

def features(x):
    # x: count, arm, path, metric
    out=[]
    for scale in (1,2):
        r=x[...,0]-scale*x[...,1]
        cut=np.sort(r,axis=-1)[...,r.shape[-1]//10-1,None]
        out.append(np.stack((r,cut-10*np.maximum(0,cut-r)),axis=-1))
    return np.mean(out,axis=0)

def dp(reward):
    K=len(reward)
    paths={0:(0.,())}
    for row in reward:
        nxt={}
        for n,(r,path) in paths.items():
            for m,inc in enumerate(row):
                if n+m>2*K:continue
                if n+m not in nxt or r+inc>nxt[n+m][0]:
                    nxt[n+m]=(r+inc,path+(m,))
        paths=nxt
    return 20+10*np.array(paths[2*K][1])

def expected(gap,sd):
    s=sd[:,None]*np.sqrt(1/20-1/np.arange(20,61,10))
    z=np.divide(np.abs(gap[:,None]),s,out=np.zeros_like(s),where=s>0)
    return s*(np.exp(-z*z/2)/np.sqrt(2*np.pi)-z*.5*np.vectorize(math.erfc)(z/np.sqrt(2))).clip(min=0)

def budget(pilot,pairs):
    assert pilot.shape[2]==20
    K=len(pairs)
    x=features(pilot)
    diff=x[:,1]-x[:,0]
    gap=diff.sum(-1).mean(-1)
    sd=diff.sum(-1).std(-1,ddof=1)
    raw=diff[...,0].std(-1,ddof=1)
    votes=(6*pairs[:,6,None]-5*pairs[:,7:]>0).sum(1)
    order=np.argsort(-np.minimum(votes,6-votes),kind='stable')
    vote=np.full(K,20)
    vote[order[:K//2]]=60
    if K%2:vote[order[K//2]]=40
    ans=np.stack([dp(expected(gap,sd)),np.full(K,40),dp(-sd[:,None]**2/np.arange(20,61,10)),vote,dp(expected(gap,raw)),np.full(K,20),np.full(K,60)])
    assert (ans[:5].sum(1)==40*K).all()
    return ans

def decide(bank,pairs):
    alloc=budget(bank[:,:,:20],pairs)
    act=np.empty_like(alloc,dtype=bool)
    for j,row in enumerate(alloc):
        for n in np.unique(row):
            take=row==n
            u=features(bank[take,:,:n]).sum(-1).mean(-1)
            act[j,take]=u[:,1]>u[:,0]
    return alloc,act
