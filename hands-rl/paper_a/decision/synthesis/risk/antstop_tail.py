"""Descriptive decomposition of the bounded tail error. No policy selection."""
import csv
import numpy as np
from antstop_fit import root, raw, names, verify

def tail(y):
    order = np.argsort(y,kind="stable")[:len(y)//10]
    return order,y[order].mean()

def decompose(x,g):
    old,c0 = tail(x)
    new,c1 = tail(x+g)
    lower = tail(g)[1]
    upper = g[old].mean()
    gain = c1-c0
    assert lower-1e-12 <= gain <= upper+1e-12
    y = x+g
    q = y[new].max()
    removed = np.setdiff1d(old,new)
    added = np.setdiff1d(new,old)
    migration = ((y[removed]-q).sum()+(q-y[added]).sum())/len(old)
    np.testing.assert_allclose(migration,upper-gain,atol=1e-12)
    return np.array([lower,gain,upper,migration,len(added)/len(old)])

def report():
    verify()
    ex = decompose(np.array([0.,1.]+[10.]*8),np.array([2.,-3.]+[0.]*8))
    np.testing.assert_allclose(ex,[-3,-2,2,4,1])
    with (root/"tests.csv").open() as f:
        checks = {(int(r["lag"]),float(r["sigma"]),r["reference"]):float(r["difference"])
                  for r in csv.DictReader(f) if r["endpoint"]=="tail"}
    rows = [["lag","sigma","reference","tail_of_difference","true_tail_gain",
             "fixed_membership_gain","optimism","fraction_replaced"]]
    for c in range(4):
        lag = c//2
        sigma = .4*(c%2)
        idx = np.load(root/f"choices{c}.npz")["index"][:,0]
        outcomes = np.stack([raw(lag,4+c%2,0,i,f)[1] for i in range(3) for f in range(3)])
        online = np.take_along_axis(outcomes[:,None],idx[...,None],axis=-1)[...,0]-.055*(idx>0)
        for j,label in enumerate(names[1:4],1):
            v = np.mean([decompose(y[j],y[0]-y[j]) for y in online],axis=0)
            charge = 0 if j==2 else .055*60*(16-lag)/200
            np.testing.assert_allclose(v[1]-charge,checks[lag,sigma,label],atol=1e-12)
            rows.append([lag,sigma,label,*v])
    with (root/"tail.csv").open("w",newline="") as out:
        csv.writer(out,lineterminator="\n").writerows(rows)
if __name__ == "__main__":
    report()
