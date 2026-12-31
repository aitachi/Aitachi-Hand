from pathlib import Path
import numpy as np,csv,hashlib
from scipy.stats import t
from summary import save
q=Path('pricing')
for k,v in __import__('json').loads((q/'lock.json').read_text()).items():
    assert hashlib.sha256((Path('..')/k).read_text().encode()).hexdigest()==v
names=['mean','w10','w25','w50','coarse','coarsePlus','fine','finePlus']
rows=[['task','broad','reference','endpoint','difference','lo','hi','wins']]
cells=[['task','broad','regime','method','mean','lower10','bill','second_option']]
draws=[['task','broad','method','draw','mean','lower10','bill','option']]
for k in ['pendulum','cart']:
    for b in [0,1]:
        z=np.load(q/(k+str(b)+'.npz'))
        data=z['data'].astype(float).reshape(6,8,2,30,3)
        for i,n in enumerate([8,16]):
            grid=z['grid'+str(n)].astype(float)
            rank=grid[...,0]+np.array([0.,.5])[:,None,None]*grid[...,1]
            np.testing.assert_array_equal(z['picks'][i],rank.argmax(1))
            np.testing.assert_allclose(data[:4,4+i*2],data[:4,5+i*2])
        v=data[0]
        pick=(v[...,0]+.5*v[...,1]).argmax(1)
        x=data[1:,np.arange(8)[:,None],pick,np.arange(30),:]
        a=x[:3].mean(0)
        print(k,b,'mean, .25, fine',np.round(a[[0,2,6]].mean(1),5))
        for j,name in enumerate(names):
            for i,r in enumerate(['nominal','expensive','fast','triple','late','pooled']):
                cells.append([k,b,r,name,*(x[i,j] if i<5 else a[j]).mean(0),pick[j].sum()])
            for i,p in enumerate(a[j]):
                draws.append([k,b,name,i,*p,pick[j,i]])
        for j in (0,6):
            for i,label in enumerate(['mean','lower10']):
                d=a[2,:,i]-a[j,:,i]
                w=t.ppf(1-.025/16,29)*d.std(ddof=1)/np.sqrt(30)
                rows.append([k,b,names[j],label,d.mean(),d.mean()-w,d.mean()+w,int(sum(d>0))])
                print(names[j],label,np.round(rows[-1][4:],5))
for f,y in zip(['tests','cells','pairs'],[rows,cells,draws]):save(q/(f+'.csv'),y)

