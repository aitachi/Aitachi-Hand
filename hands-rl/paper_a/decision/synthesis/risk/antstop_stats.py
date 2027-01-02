"""Predeclared motor-conditional intervals and calibration amortization."""
from antstop_fit import (np, root, verify, names, raw, conditions, prices,
                         actions, predict, local)
import csv

def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)

def endpoints(x):
    k = x.shape[-1]//10
    return np.stack((x.mean(-1), np.partition(x,k-1,axis=-1)[...,:k].mean(-1)), -1)

def choices(lag,b,i,f):
    x,y = raw(lag,b,0,i,f)
    with np.load(root/f"fit{lag}{f}.npz") as d:
        options = actions(predict(d["w"],x),d["levels"])
        sel = d["selection"][i]
    idx = np.empty((len(conditions),len(names),len(y)),int)
    for j,(_,q,_) in enumerate(conditions):
        for a,label in enumerate(names):
            k = sel[q,a]
            idx[j,a] = k if label in ("grid","sparse","never") else options[:,k]
    assert not idx[:,3].any() and idx.max()<=16-lag
    np.testing.assert_array_equal(idx[[1,3]],idx[[0,0]])
    return idx,y[np.arange(len(y)),idx]

def intervals(r,cell):
    rng = np.random.default_rng(353990000+cell)
    estimates = np.zeros((20000,3,2))
    for m in r:
        for j in range(0,len(estimates),500):
            idx = rng.integers(0,200,(500,200))
            e = endpoints(m[:,idx])
            estimates[j:j+500] += np.moveaxis(e[:1]-e[1:],0,1)/len(r)
    return np.quantile(estimates,[.025/24,1-.025/24],axis=0)

def report():
    verify()
    tests = [['lag','sigma','reference','endpoint','difference','lower','upper','positive_motors','tied_motors']]
    fields = ['lag','sigma','price','mode','algorithm','method','mean','tail','order_rate','physical','fee','calibration','online_mean','online_tail']
    cells = [fields]
    motors = [fields+['seed']]
    volume = [['lag','sigma','reference','bills','mean_200','tail_200','mean_2000','tail_2000','mean_inf','tail_inf','minimum_integer_volume_for_both']]
    groups = ['ppo','sac','td3']
    for c in range(4):
        lag,sig = c//2,.40*(c%2)
        idx,u = [np.stack(v) for v in zip(*(choices(lag,4+c%2,i,f) for i in range(3) for f in range(3)))]
        np.savez_compressed(root/f'choices{c}.npz', index=idx.astype('uint8'))
        for p,(cost,_,mode) in enumerate(conditions):
            fee = prices[cost]*(idx[:,p]>0)
            r = u[:,p]-fee
            charge = prices[cost]*60*(16-lag)*local
            billed = r-charge[None,:,None]/200
            ep = endpoints(billed)
            online = endpoints(r)
            np.testing.assert_allclose(ep, online-charge[None,:,None]/200,atol=1e-12)
            if p==0:
                lo,hi = intervals(billed[:,:4],c)
                for a,label in enumerate(names[1:4]):
                    d = ep[:,0]-ep[:,a+1]
                    for h,key in enumerate(['mean','tail']):
                        tests.append([lag,sig,label,key,d[:,h].mean(),lo[a,h],hi[a,h],
                                      (d[:,h]>0).sum(),(d[:,h]==0).sum()])
                    rawdiff = (online[:,0]-online[:,a+1]).mean(0)
                    costdiff = charge[0]-charge[a+1]
                    v = int(np.floor(costdiff/rawdiff.min()))+1 if rawdiff.min()>0 else 'none'
                    np.testing.assert_allclose(d.mean(0),rawdiff-costdiff/200,atol=1e-12)
                    volume.append([lag,sig,label,costdiff,*d.mean(0),*(rawdiff-costdiff/2000),*rawdiff,v])
                    print(c,label,np.round(d.mean(0),5),np.round(rawdiff,5),v,flush=True)
            for j,label in enumerate(names):
                s = np.column_stack([ep[:,j],(idx[:,p,j]>0).mean(-1),u[:,p,j].mean(-1),
                                     fee[:,j].mean(-1),np.full(9,charge[j]/200),online[:,j]])
                for a,row in enumerate(s):
                    motors.append([lag,sig,prices[cost],mode,groups[a//3],label,*row,38100+a%3])
                for a,key in enumerate(groups+['all']):
                    cells.append([lag,sig,prices[cost],mode,key,label,*(s if a==3 else s[3*a:3*a+3]).mean(0)])
    assert len(tests)==25
    for name,rows in [('tests',tests),('motors',motors),('cells',cells),('volume',volume)]:
        write(name,rows)

if __name__=='__main__':
    report()
