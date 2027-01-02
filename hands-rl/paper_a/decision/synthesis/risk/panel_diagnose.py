"""Post-test diagnostics. Hold all .055 choices fixed. No optimization of test policies."""
import csv
import numpy as np
from panel_fit import read, menu, root, verify, names
from panel_stats import dump

def endpoints(r):
    x = np.sort(r.reshape(3,-1),axis=-1)
    return np.array([x.mean(),x[:,:x.shape[-1]//10].mean()])

def limit(u,z,base):
    # Lower-tail and average surplus against refusal decrease strictly because
    # each active calibration strategy pays a strictly positive pilot fee.
    assert (z>0).all()
    d = endpoints(u)-base
    if d.min()<=0:
        return [*d,0.,'none']
    lo,hi = 0.,d[0]/z.mean()+1
    for _ in range(60):
        c = (lo+hi)/2
        if (endpoints(u-c*z)-base).min()>0:lo=c
        else:hi=c
    v = endpoints(u-lo*z)-base
    assert abs(v.min())<1e-10
    # A supporting face at the crossing has the same break-even ratio.
    if v.argmin()==0:
        ratio = d[0]/z.mean()
    else:
        order = np.argsort((u-lo*z).reshape(3,-1),axis=1)[:,:480]
        exposure = np.take_along_axis(z.reshape(3,-1),order,axis=1).mean()
        outcome = np.take_along_axis(u.reshape(3,-1),order,axis=1).mean()
        ratio = (outcome-base[1])/exposure
    np.testing.assert_allclose(ratio,lo,atol=1e-10)
    return [*d,lo,("mean","tail")[v.argmin()]]

def report():
    verify()
    rows = [['lag','sigma','method','physical_mean_gain','physical_tail_gain','price_ceiling',
             'binding','fee_online','fee_calibration','net_mean_gain','net_tail_gain']]
    random = [['lag','sigma','delta_mean','delta_tail','delta_order_rate','retained','nominated']]
    with (root/'cells.csv').open() as f:
        checks = {(int(a['lag']),float(a['sigma']),a['method']):np.array([float(a['mean']),float(a['tail'])])
                  for a in csv.DictReader(f) if a['mode']=='primary'}
    for c in range(4):
        lag,sig = c//2,.4*(c%2)
        data = [read(lag,3+c%2,f) for f in range(3)]
        y = np.stack([r[0] for r in data])
        with np.load(root/f'fit{lag}.npz') as d:
            winners,bills,proposals = (d[k][:,0] for k in ('choice','bills','nominee'))
        base = endpoints(y[:,:,0])
        for j,name in enumerate(names):
            if name=='never': continue
            candidates = np.stack([menu(z,t,name=='dense') for _,z,t in data])
            def orders(k):
                return candidates[np.arange(3)[:,None,None],np.arange(200),k[:,:,None]]
            idx = orders(winners[:,j])
            u = y[np.arange(3)[:,None,None],np.arange(200),idx]
            z = (idx>0)+bills[:,j,:,None]/200.
            net = endpoints(u-.055*z)
            np.testing.assert_allclose(net,checks[lag,sig,name],atol=1e-11)
            rows.append([lag,sig,name,*limit(u,z,base),.055*(idx>0).mean(),
                         .055*bills[:,j].mean()/200,*(net-base)])
            if j!=0:continue
            # Uniform subsets among nominated panels, holding confirmation invoices
            # and per-motor number retained fixed. Pool across randomizations first.
            proposed = orders(proposals[:,j])
            k = (winners[:,j]>0).sum(-1)
            n = (proposals[:,j]>0).sum(-1)
            assert (n>0).all() and (n>=k).all()
            a = []
            for f in range(3):
                # Exact integer replication of the marginal inclusion probability k/n.
                q = np.zeros((n[f],24,200),int)
                q[:k[f]]=proposed[f]
                r = y[f,np.arange(200),q]-.055*((q>0)+bills[f,j,:,None]/200.)
                w = np.sort(r.ravel())
                a.append([w.mean(),w[:len(w)//10].mean(),(q>0).mean()])
            delta = np.r_[net,(idx>0).mean()]-np.mean(a,0)
            random.append([lag,sig,*delta,k.sum(),n.sum()])
    dump('frontier',rows)
    dump('retention',random)

if __name__=='__main__':
    report()
