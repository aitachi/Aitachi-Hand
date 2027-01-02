from branch_stats import Path,write,t,np
q=Path('domain')
names=['separate','pooled','neutral','strong','nominal','mixed_grid','nominal_grid']
cells=[['gravity','method','mean','tail','bill','second_options']]
tests=[['gravity','reference','endpoint','estimate','lo','hi','wins','ties']]
pairs=[['gravity','method','draw','mean','tail','bill','option']]
data=[];options=[]
for b in [0,1]:
    z=np.load(q/f'b{b}.npz')
    assert int(z['seed'])==263910000+b*50000
    for key in ('checks','nominal_checks'):assert len(np.unique(z[key],axis=0))==147
    for key in ('','_nominal'):
        scores=z['grid'+key].astype(float)
        rank=scores[...,0]+np.array([0.,.5])[:,None,None]*scores[...,1]
        np.testing.assert_array_equal(rank.argmax(1),z['pick'+key])
    a=z['data'].astype(float).reshape(5,7,2,30,3)
    assert np.isfinite(a).all()
    pick=(a[0,...,0]+.5*a[0,...,1]).argmax(1)
    data.append(a[1:,np.arange(7)[:,None],pick,np.arange(30)])
    options.append(pick)
x=np.concatenate(data,2)
pick=np.concatenate(options,1)
for i,f in enumerate([.75,.8,1.,1.2]):
    for j,key in enumerate(names):
        cells.append([f,key,*x[i,j].mean(0),pick[j].sum()])
        for b,r in enumerate(x[i,j]):pairs.append([f,key,b,*r,pick[j,b]])
    for j in [1,2,4,5]:
        for h,ep in enumerate(['mean','tail']):
            d=x[i,0,:,h]-x[i,j,:,h]
            w=t.ppf(1-.025/32,59)*d.std(ddof=1)/np.sqrt(60)
            tests.append([f,names[j],ep,d.mean(),d.mean()-w,d.mean()+w,sum(d>0),sum(d==0)])
            print(f,names[j],ep,np.round(tests[-1][3:6],5))
for f,r in [('tests',tests),('cells',cells),('pairs',pairs)]:write(q/(f+'.csv'),r)
