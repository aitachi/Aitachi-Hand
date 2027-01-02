"""Cross new calibration panels with new reset draws without inflating sample sizes."""
import csv
from panel_fit import root, names, prices, cases, verify, read, menu, np

def tail(x):
    n = x.shape[-1]//10
    assert 10*n==x.shape[-1]
    return np.partition(x,n-1,axis=-1)[...,:n].mean(-1)

def identity(r):
    """Mean conditional lower tail minus unconditional lower tail, panel x start."""
    y = r.reshape(*r.shape[:-2],-1)
    q = np.sort(y,axis=-1)[...,y.shape[-1]//10-1,None,None]
    conditional = tail(r)
    regret = conditional-(q[...,0]-10*np.maximum(q-r,0.).mean(-1))
    gap = conditional.mean(-1)-tail(y)
    assert np.min(regret)>-1e-10
    np.testing.assert_allclose(regret.mean(-1),gap,atol=1e-11,rtol=0)
    return gap

def outcomes(lag,b,f):
    y,z,t = read(lag,b,f)
    sparse,full = menu(z,t),menu(z,t,True)
    with np.load(root/f"fit{lag}.npz") as d:
        k,a,nominee = (d[key][f] for key in ("choice","bills","nominee"))
    data = []
    for p,h,_ in cases:
        cost = prices[p]
        idx = np.stack([(full if name=="dense" else sparse)[:,k[h,i]].T
                         for i,name in enumerate(names)])
        physical = y[np.arange(len(y)),idx]
        fee = cost*(idx>0)
        calibration = cost*a[h]/200
        net = physical-fee-calibration[...,None]
        assert net.shape==(7,24,200) and np.isfinite(net).all()
        gap = identity(net)
        assert abs(gap[3])<1e-11
        panel_tail = tail(net).mean(-1)
        whole_tail = tail(net.reshape(7,-1))
        table = np.column_stack([net.mean((1,2)),whole_tail,panel_tail,gap,
                    a[h].mean(-1),(idx>0).mean((1,2)),calibration.mean(-1)])
        extra = np.column_stack([(nominee[h]>0).sum(-1),(k[h]>0).sum(-1),
                    physical.mean((1,2)),fee.mean((1,2)),identity(physical-fee)])
        np.testing.assert_allclose(table[:,0],extra[:,2]-extra[:,3]-table[:,6],atol=1e-11)
        data.append((net,table,extra))
    return [np.stack(x) for x in zip(*data)]

def product_bootstrap(r,cell):
    # Draw panel and start IDs separately. Methods share both sets of indices.
    rng = np.random.default_rng(369510000+cell)
    B = 10000
    value = np.zeros((B,4,2))
    for motor in r:
        pi = rng.integers(0,24,(B,24))
        xi = rng.integers(0,200,(B,200))
        for s in range(0,B,50):
            block = slice(s,s+50)
            z = motor[:,pi[block,:,None],xi[block,None,:]].reshape(4,50,-1)
            value[block,:,0]+=z.mean(-1).T/3
            value[block,:,1]+=tail(z).T/3
    return np.quantile(value[:,:1]-value[:,1:],[.025/24,1-.025/24],axis=0)

def dump(name,rows):
    with (root/f"{name}.csv").open("w",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(rows)

def report():
    verify()
    # With constant outcomes per panel, averaging conditional tails misses all between-panel risk.
    np.testing.assert_allclose(identity(np.repeat([[0.],[2.]],10,axis=1)),1.)
    tests = [["lag","sigma","reference","endpoint","difference","lower","upper"]]
    cells = [["lag","sigma","price","mode","method","mean","tail","panel_tail","gap",
              "bills","order_rate","calibration"]]
    motors = [cells[0]+["seed","nominated","retained","physical","online_fee","gap_excl_calibration"]]
    for c in range(4):
        lag,sigma = c//2,.4*(c%2)
        y,v,u = [np.stack(x) for x in zip(*(outcomes(lag,3+c%2,f) for f in range(3)))]
        assert y.shape==(3,5,7,24,200)
        lo,hi = product_bootstrap(y[:,0,:4],c)
        avg = v.mean(0)
        for a,ref in enumerate(names[1:4]):
            diff = avg[0,0,:2]-avg[0,a+1,:2]
            print(c,ref,np.round(diff,6),np.round(lo[a],6),np.round(hi[a],6),flush=True)
            for h,key in enumerate(["mean","tail"]):
                tests.append([lag,sigma,ref,key,diff[h],lo[a,h],hi[a,h]])
        for p,(k,_,mode) in enumerate(cases):
            for j,name in enumerate(names):
                tag = [lag,sigma,prices[k],mode,name]
                cells.append([*tag,*avg[p,j]])
                for f in range(3):
                    motors.append([*tag,*v[f,p,j],48210+f,*u[f,p,j]])
    assert len(cells)==141 and len(tests)==25 and len(motors)==421
    for key,rows in [("tests",tests),("cells",cells),("motors",motors)]:
        dump(key,rows)

if __name__=="__main__":
    report()
