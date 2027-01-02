"""Fit only source ledgers. All prices and options fixed before target simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np,hashlib,json
from pathlib import Path
root=Path('walker')
prices=np.array([.055,.005,.165])
regs=[.001,.05]
names=['loo','greedy','ordinary','neutral','grid','sparse','never']
def digest(p):
    return hashlib.sha256(p.read_text(encoding='utf8').encode() if p.suffix=='.py' else p.read_bytes()).hexdigest()
def raw(lag,b,k,i,fold):
    z=np.load(root/f'bank{lag}{b}{k}{i}.npz')
    assert z['source_index'][fold]==(fold+k)%3
    assert (z['source_index'][fold]!=fold)==(b<3)
    assert z['seed']==333910000+lag*1000000+b*100000+k*10000+i*100
    assert z['pre_error']<=1e-6
    q=z['q'][fold].astype(float);a=z['a'][fold].astype(float)
    pre=np.concatenate([q[:,:1],q[:,:-1]],axis=1)
    act=np.concatenate([a[:,:1]*0,a[:,:-1]],axis=1)
    x=np.concatenate([q,pre,(q-pre)/.008,act],axis=2)
    y=z['utility'][fold].astype(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    n={1:120,2:60,3:400,4:400}[b]
    assert x.shape==(n,16,30) and y.shape==(n,17-lag,16)
    for j in range(16-lag):
        np.testing.assert_array_equal(y[:,j+1,:j+lag],y[:,0,:j+lag])
    return np.concatenate([x,abs(x)],axis=2)[:,:16-lag],y.sum(2)
def bank(lag,b,f):
    d=[raw(lag,b,k,i,f) for k in [1,2] for i in range(3)]
    return tuple(np.stack(x) for x in zip(*d))
def net(y):
    return y[None]-prices.reshape(-1,1,1,1)*(np.arange(y.shape[-1])>0)
def labels(y):
    r=net(y)
    q=np.quantile(y[:,:,0],.1,axis=1)[None,:,None,None]
    z=.75*r-2.5*np.maximum(q-r,0.)
    return np.stack([a[...,1:]-a[...,:1] for a in [z,z,z,r]],axis=1)
def fit(x,y,reg):
    # Z is flattened only over motors and paths, never across time.
    n=x.shape[0]*x.shape[1]
    x=x.reshape(n,*x.shape[2:])
    gains=labels(y).reshape(12,n,-1)
    payoff=np.zeros((12,n))
    weights=[]
    for j in reversed(range(x.shape[1])):
        u=x[:,j]
        mu=u.mean(0)
        sd=u.std(0).clip(1e-6)
        z=(u-mu)/sd
        r=np.linalg.solve(z.T@z+n*reg*np.eye(z.shape[1]),z.T)
        leverage=(r.T*z).sum(1)+1/n
        assert leverage.max()<1
        # Future option value is zero for the greedy control.
        payoff[1::4]=0.
        target=gains[:,:,j]-payoff
        w=(target@r.T)/sd
        intercept=target.mean(1)-w@mu
        p=w@u.T+intercept[:,None]
        loo=(p[::4]-target[::4]*leverage)/(1-leverage)
        p[::4]=loo
        payoff=np.where(p>0,gains[:,:,j],payoff)
        weights.append(np.column_stack([w,intercept]))
    return np.stack(weights[::-1],axis=1).reshape(3,4,x.shape[1],-1)
def stop(w,x):
    z=np.einsum('prmtf,bntf->prmbnt',w[...,:-1],x,optimize=False)+w[..., -1][:,:,:,None,None,:]
    return np.where((z>0).any(-1),np.argmax(z>0,axis=-1)+1,0)
def quality(r,axis):
    n=r.shape[axis]//10
    return r.mean(axis)+np.take(np.sort(r,axis=axis),np.arange(n),axis=axis).mean(axis)
def calibrate(lag,f):
    x,y=bank(lag,1,f)
    w=np.stack([fit(x,y,a) for a in regs],axis=1)
    x,y=bank(lag,2,f)
    choices=stop(w,x)
    r=net(y)
    value=np.take_along_axis(r[:,None,None],choices[...,None],axis=-1)[...,0]
    valid=quality(value,-1).mean(-1)
    selected=valid.argmax(1)
    grid=quality(r,2).mean(1)
    mask=np.arange(grid.shape[1])
    sub=np.where((mask==0)|(mask%2==1),grid,-np.inf)
    return dict(w=w,valid=valid,selected=selected,grid=grid,full=grid.argmax(1),sparse=sub.argmax(1))
def files():
    return [Path('walker_fit.py'),root/'lock.json',root/'observer.npz']+sorted(root.glob('bank?[12]*.npz'))+sorted(root.glob('fit??.npz'))
def verify():
    assert json.loads((root/'fit_lock.json').read_text())=={str(p.as_posix()):digest(p) for p in files()}
if __name__=='__main__':
    assert not (root/'fit_lock.json').exists()
    for lag in range(2):
        for f in range(3):
            res=calibrate(lag,f)
            print(lag,f,res['selected'][0],res['full'],flush=True)
            np.savez_compressed(root/f'fit{lag}{f}.npz',**res)
    assert len(files())==33
    (root/'fit_lock.json').write_text(json.dumps({p.as_posix():digest(p) for p in files()}))
    verify()
