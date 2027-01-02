"""Independent consistency checks over the A170 archive and figure sources."""
from pathlib import Path
import numpy as np,csv,json,hashlib
from scipy.stats import t
import matplotlib.pyplot as plt
folders=['crossed','split','branch','angle','latency','guard','gravity','domain','memory','observer','innovation']
def rows(file):return list(csv.DictReader(Path(file).open()))
def verify():
    for folder in folders:
        for f,h in json.loads((Path(folder)/'lock.json').read_text()).items():
            p=Path(f) if folder in folders[:2] else Path('..')/f
            x=p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()
            assert hashlib.sha256(x).hexdigest()==h,f
    for name in ['latency','guard']:
        vals=rows(name+'/pairs.csv')
        data=[r for r in vals if r['profile']=='primary' and r['trained_delay']==r['tested_delay']]
        tests=rows(name+'/tests.csv')
        for z in tests:
            def arr(key):
                rr=[r for r in data if (r['task'],r['trained_delay'],r['method'])==(z['task'],z['delay'],key)]
                assert len(rr)==60
                return np.array([float(r[z['endpoint']]) for r in sorted(rr,key=lambda r:int(r['draw']))])
            d=arr('angle' if name=='latency' else 'guard')-arr(z['reference'])
            h=t.isf(.025/len(tests),59)*np.linalg.norm(d-d.mean())/np.sqrt(60*59)
            np.testing.assert_allclose([d.mean(),d.mean()-h,d.mean()+h],list(map(float,[z[k] for k in ['estimate','lo','hi']])),atol=1e-10)
    for f in Path('memory').glob('cell*.npz'):
        a,b,c=np.load(f)['scores']
        for x in (a,b,c):np.testing.assert_allclose(x.sum(0),0,atol=1e-11)
        np.testing.assert_allclose(a[2],b[2],atol=1e-10)
    x=np.load('innovation/blocks.npz')['scores']
    np.testing.assert_allclose(x[...,0]+x[...,2]+x[...,3],0,atol=1e-11)
    d=x[:,1]-x[:,0]
    lo,hi=t.interval(1-.05/40,29,loc=d.mean(1)[:,:2],scale=d.std(1,ddof=1)[:,:2]/np.sqrt(30))
    target=rows('innovation/tests.csv')
    for key,ar in [('lo',lo),('hi',hi),('change',d.mean(1)[:,:2])]:
        np.testing.assert_allclose(ar.flatten(),[float(r[key]) for r in target],atol=1e-10)
    print('11 source locks, 56 training and 40 stress contrasts, memory and accounting verified')
def plot():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','text.color':'#143750','axes.labelcolor':'#143750'})
    fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for i,task in enumerate(['pendulum','cart']):
        ax=axes[i]
        ax.axhline(0,color='#233949',ls='--',lw=1)
        for lag in [0,1]:
            for j,ep in enumerate(['mean','tail']):
                s=[r for r in rows('innovation/tests.csv') if (r['task'],r['delay'],r['endpoint'])==(task,str(lag),ep)]
                x,v,l,h=np.array([[float(r[k]) for r in s] for k in ['sigma','change','lo','hi']])
                ax.errorbar(x,v,[v-l,h-v],marker='so'[lag],ms=4,capsize=3,ls=['-','--'][lag],lw=1.6,color=['#097672','#bd4b12'][j],label=['Mean','Lower 10%'][j]+[' · now',' · lag'][lag])
        ax.set_title(['Pendulum','CartPole'][i])
        ax.set_xticks([0,.1,.3,.6,1.2])
        ax.set_xlabel('Angular velocity innovation SD (rad/s)')
        ax.set_ylabel('Refresh minus observer')
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False,fontsize=9)
    fig.savefig('../unseen.png',bbox_inches='tight',dpi=190)
if __name__=='__main__':verify();plot()
