"""Matched action tree for a two-decision sensing problem."""
from pathlib import Path
import sys
import numpy as np
import torch as t
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"contact_value"))
from servo import init,mean,step
NAMES=['ppo','a2c','trpo','sac','td3']
R=Path("runs")

def library(name):
    with np.load(BASE/'bound'/'runs'/f'{name}.npz') as f:
        return tuple(t.as_tensor(f[k]) for k in ['task','method','w'])

@t.no_grad()
def simulate(lib,n,seed,shock=.14):
    t.manual_seed(seed)
    task,method,w=lib
    x,v,k=init(task,n)
    a=.64*t.rand_like(x)-.32
    m=a+.05*t.randn_like(x)
    peak=t.zeros_like(x)
    for j in range(16):
        x,v,load=step(x,v,mean(w,x,v)+a-m,k,j)
        peak=t.maximum(peak,abs(load+.08*t.randn_like(x)))
    b=(t.where(t.rand_like(x)<.45,-a,a)+.07*t.randn_like(x)).clip(-.4,.4)
    z=b+.18*t.randn_like(x)
    pilot=(.55*z).clip(-.4,.4)
    first=(b+.045*t.randn_like(x)).clip(-.4,.4)
    after=(b+(k[-1]==18)*shock*t.randn_like(x)).clip(-.4,.4)
    second=(after+.045*t.randn_like(x)).clip(-.4,.4)
    hit=peak>.4
    tau=.05**2+.07**2
    K=tau/(tau+.18**2)
    s=t.tanh(m*z/(tau+.18**2)+.5*np.log(.55/.45))
    residual=K*z+(1-K)*m*s-pilot
    sig=(K*.18**2+(1-K)**2*m*m*(1-s*s)+residual**2).sqrt()
    E=x*x+.18*v*v
    f0=t.stack([abs(m)*4,abs(z)*3,abs(residual)*12,sig*8,abs(x)*5,abs(v)*2,t.log1p(peak),x*residual*50,v*residual*20,t.exp(-E/.06),-w[:,0,None].expand_as(x)/3],-1)
    X=x.expand(2,-1,-1)
    V=v.expand_as(X)
    corr=t.stack([pilot,first])
    err=[]
    for j in range(4):
        u=mean(w,X,V)
        xn,vn,L=step(X,V,u+(b if j<2 else after)-corr,k,16+j)
        err.append(((vn-V)/.08+.4*V+.7*X+L+.08*t.randn_like(L))/3-u)
        X,V=xn,vn
    e=(err[2]+err[3])/2
    pre=(err[0]+err[1])/2
    shift=e-pre
    Y=X*X+.18*V*V
    extra=t.stack([abs(e)*10,abs(pre)*10,abs(shift)*10,abs(X)*6,abs(V)*3,e*X*50,e*V*20,t.exp(-Y/.06),abs(corr-z)*5,abs(e+shift)*6,abs(e)*t.exp(-Y/.06)*10],-1)
    f1=t.cat([f0.expand(2,-1,-1,-1),extra],-1)
    X=X.repeat_interleave(2,0)
    V=V.repeat_interleave(2,0)
    corrections=t.stack([pilot,second,first,second])
    for j in range(4,16):
        X,V,_=step(X,V,mean(w,X,V)+after-corrections,k,j+16)
    energy=X.square()+.18*V.square()
    return dict(f0=f0.reshape(-1,11).clip(-5,5),f1=f1.reshape(2,-1,22).clip(-5,5),method=method.repeat_interleave(n),event=k[-1].flatten(),hit=hit.flatten(),ok=(energy<.04).float().reshape(4,-1).T,y=t.exp(-energy/.06).reshape(4,-1).T,task=task.repeat_interleave(n))

def join(ds):
    return {k:t.cat([d[k] for d in ds],dim=int(k=='f1')) for k in ds[0]}
