"""Calibrate realized marginal packet gain on paired branches only."""
import csv,json,sys
from pathlib import Path
import numpy as np

P=Path('runs')
METHODS=['ppo','a2c','trpo','sac','td3']
PRICE=.01

def read(name):
    with np.load(P/(name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def inputs(d):
    return {k:d[k] for k in ('state','history','w')}

def features(d,c):
    m,z,x,v=d['state'].astype(float).transpose(2,0,1)
    h=d['history'].astype(float)
    u,b,j,p=d['w'].astype(float).T[:,:,None]
    motor=np.tanh(x*u+v*b+j*abs(x)*x+p*abs(v)*v)
    one=np.ones_like(x)
    base=[one,abs(m),abs(z),abs(abs(m)-abs(z)),abs(x),abs(v),abs(motor)]
    if c.get('slope'):base.extend([one*u,one*b,one*j,one*p])
    load=abs(h[...,4])
    jump=abs(np.diff(h[...,3],axis=-1))
    peak=np.log1p(load.max(-1))
    recent=np.log1p(load[...,-5:].max(-1))
    impulse=np.log1p(jump[...,-5:].max(-1))
    if c.get('load'):base.extend([peak,recent,impulse,(load[...,-5:]>.25).mean(-1)])
    noise=.18**2
    tau=.05**2+.07**2
    K=tau/(noise+tau)
    sign=np.tanh(m*z/(noise+tau)+.5*np.log(.55/.45))
    mu=K*z+(1-K)*m*sign
    var=K*noise+(1-K)**2*m*m*(1-sign**2)
    residual=mu-np.clip(.55*z,-.4,.4)
    risk=30*(var+residual**2-.045**2)
    if c.get('risk'):base.extend([risk,10*residual*x,10*residual*v,10*residual*motor])
    if c.get('cross'):base.extend([risk*u,risk*b,risk*peak,risk*recent,risk*impulse])
    if c.get('strength'):
        for edge in [.75,2.5]:
            scale=1/(1+np.exp(np.clip(6*(u+edge),-30,30)))
            base.extend([scale*feature for feature in [one,risk,10*residual*x,10*residual*v,abs(x),abs(v)]])
    return np.stack(base,-1)

def fit(d,c):
    a=features(inputs(d),c)
    g=(d['y'][:,:4,:,1].astype(float)-d['y'][:,:4,:,0]).transpose(0,2,1)
    a=a.reshape(-1,a.shape[-1]);g=g.reshape(-1,4)
    reg=c.get('reg',1)*np.eye(a.shape[1]);reg[0,0]=.00001
    if c.get('cal'):
        keys=np.repeat(np.arange(len(d['w']))%3,d['y'].shape[2])
        pred=np.empty_like(g)
        for group in range(3):
            k=keys!=group
            pred[~k]=a[~k]@np.linalg.solve(a[k].T@a[k]+reg,a[k].T@g[k])
        strata=np.repeat(np.digitize(-d['w'][:,0],[.75,2.5]),d['y'].shape[2])
        offsets=[]
        for group in range(3):
            mask=strata==group
            selected=(pred[mask]<PRICE)
            err=((g[mask]-pred[mask])*selected).sum(0)/(20+selected.sum(0))
            offsets.append(err)
        return np.vstack([np.linalg.solve(a.T@a+reg,a.T@g),offsets])
    if c.get('margin'):
        keys=np.repeat(d['task'],d['y'].shape[2])
        def part(mask):
            return np.linalg.solve(a[mask].T@a[mask]+reg,a[mask].T@g[mask])
        return np.stack([part(keys!=t) for t in np.unique(keys)])
    return np.linalg.solve(a.T@a+reg,a.T@g)

def forecast(d,c,w):
    if c.get('cal'):
        idx=np.digitize(-d['w'][:,0],[.75,2.5])
        score=features(inputs(d),c)@w[:-3]+w[-3:][idx,None,:]
    elif c.get('margin'):
        f=features(inputs(d),c)
        votes=np.stack([f@u for u in w])
        score=votes.mean(0)+c['margin']*votes.std(0)
    else:score=features(inputs(d),c)@w
    return np.clip(score,-1,1).transpose(0,2,1)

def groups(d):
    allmask=np.ones_like(d['hit'],bool)
    yield 'all',allmask
    for j,method in enumerate(METHODS):yield method,allmask&(d['method'][:,None]==j)
    for j in np.unique(d['task']):yield 'plant'+str(j),allmask&(d['task'][:,None]==j)
    for timing in (99,11,18):yield 'switch'+str(timing),d['when']==timing
    yield 'contact',d['hit']
    yield 'free',~d['hit']

def metrics(d,c,w,price=PRICE):
    y=d['y'][:,:4].astype(float)
    pred=forecast(d,c,w)
    gain=y[...,1]-y[...,0]
    q=pred>price
    net=y[...,0]+q*(gain-price)
    expiry=y[...,1]-price
    blind=y[...,2]-price
    random=y[...,0]+q.mean(-1,keepdims=True)*(gain-price)
    raw=d['ok'][:,:4]
    success=np.where(q,raw[...,1],raw[...,0])
    return dict(pred=pred,gain=gain,buy=q,net=net,expiry=expiry,blind=blind,random=random,never=y[...,0],
        success=success,success_all=raw[...,1],diff=net-expiry,timing=net-random,mse=(gain-pred)**2)

def summarize(d,val):
    rows=[]
    masks=[(name,np.broadcast_to(mask[:,None,:],val['net'].shape)) for name,mask in groups(d)]
    masks.extend((f'age{4*i}',np.broadcast_to(np.arange(4)[None,:,None]==i,val['net'].shape)) for i in range(4))
    for name,mask in masks:
        if not mask.any():continue
        skip=mask&~val['buy']
        row=dict(group=name,n=mask.sum(),skips=skip.sum(),**{k:v[mask].mean() for k,v in val.items()})
        for k in ['gain','pred']:row['skip_'+k]=val[k][skip].mean() if skip.any() else ''
        assert np.isclose(row['diff'],(val['net'][mask]-val['expiry'][mask]).mean())
        rows.append(row)
    return rows

def write(name,rows):
    with open(name,'w',newline='') as f:
        z=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        z.writeheader();z.writerows(rows)

def run(i,c):
    assert 1<=i<=20 and not (P/f'review{i}.md').exists()
    if i>1:assert (P/f'review{i-1}.md').exists()
    d=read('fit'+str(i)); dev=read('dev0')
    assert (d['seed']==6100+i).all() and (dev['seed']==6200).all()
    w=fit(d,c)
    np.save(P/f'gate{i}.npy',w)
    (P/f'config{i}.json').write_text(json.dumps(c,sort_keys=True)+'\n',newline='\n')
    rows=summarize(dev,metrics(dev,c,w))
    write(P/f'audit{i}.csv',rows)
    r=rows[0]
    info=json.loads(str(d['meta']))
    print(i,'GPU',round(info['avg'],1),info['median'],'net/buy/skip est/actual/ranking',*[round(float(r[k] or 0)*100,4) for k in ['net','buy','skip_pred','skip_gain','timing']])
    print('vs expiry: all PPO A2C TRPO SAC TD3 brake buffer static early late contact free age0 4 8 12')
    print(*[round(row['diff']*100,4) for row in rows])
    print('skip%',*[round(row['skips']*100/row['n'],2) for row in rows])
    print('reward change',np.round((d['curve'][:,-1]-d['curve'][:,0]).reshape(5,-1).mean(1),3))

if __name__=='__main__':run(int(sys.argv[1]),json.loads(sys.argv[2]))
