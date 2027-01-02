from branch_stats import select,write,Path,t,np
q=Path('latency')
methods=['angle','time','roots','neutral','fine','coarse']
def audit(guard=False):
    q=Path("guard" if guard else "latency")
    methods=["guard","neutral","risk25","risk08"] if guard else ["angle","time","roots","neutral","fine","coarse"]
    family=24 if guard else 32
    tests=[['task','delay','reference','endpoint','estimate','lo','hi','wins','ties','block1','block2','worst']]
    cells=[['task','trained_delay','tested_delay','profile','method','mean','tail','bill','second_options']]
    pairs=[['task','trained_delay','tested_delay','profile','method','draw','mean','tail','bill','option']]
    streams=set()
    for i,k in enumerate(['pendulum','cart']):
        for lag in [0,1]:
            blocks=[]
            for b in range(2):
                z=np.load(q/f'{k}{lag}{b}.npz')
                seed=(227910000 if guard else 215910000)+i*1000000+lag*200000+b*50000
                assert int(z['seed'])==seed and len(np.unique(z['checks'],axis=0))==147
                used=set(range(seed,seed+147))|{seed+30000,seed+40000}|set(range(seed+2000000,seed+2000006))
                assert not streams.intersection(used)
                streams.update(used)
                if guard:
                    delta=(2*.09*.0025/16)**.5
                    assert z['bound'].shape==(147,) and z['bound'].max()<=delta+1e-6
                    np.testing.assert_allclose(z['levels'][:60],z['anchor']+np.clip(z['move'],-delta,delta),atol=1e-7)
                for j,n in enumerate([] if guard else [8,16]):
                    scores=z['grid'+str(n)].astype(float)
                    rank=scores[...,0]+np.array([0.,.5])[:,None,None]*scores[...,1]
                    np.testing.assert_array_equal(z['picks'][j],rank.argmax(1))
                x,pick=select(z['data'])
                y=z['transfer'][1:,np.arange(len(methods))[:,None]*2+pick,np.arange(30)]
                y=np.concatenate([y,y[:3].mean(0,keepdims=True)])
                blocks.append(x[-1])
                assert np.isfinite(x).all() and np.isfinite(y).all()
                for v,test_lag in [(x,lag),(y,1-lag)]:
                    for h,profile in enumerate(['nominal','double','fast','triple','forced_late','primary']):
                        if h==4:continue
                        for j,name in enumerate(methods):
                            for l,value in enumerate(v[h,j]):
                                pairs.append([k,lag,test_lag,profile,name,30*b+l,*value,pick[j,l]])
            a=np.concatenate(blocks,1)
            for j,name in enumerate(methods[1:5],1):
                for l,ep in enumerate(['mean','tail']):
                    d=a[0,:,l]-a[j,:,l]
                    w=t.ppf(1-.025/family,59)*d.std(ddof=1)/np.sqrt(60)
                    tests.append([k,lag,name,ep,d.mean(),d.mean()-w,d.mean()+w,sum(d>0),sum(d==0),*d.reshape(2,30).mean(1),d.min()])
                    print(k,lag,name,ep,np.round(tests[-1][4:7],5))
    for key in sorted(set(tuple(r[:5]) for r in pairs[1:])):
        v=np.asarray([r[5:] for r in pairs[1:] if tuple(r[:5])==key])
        assert len(v)==60 and len(np.unique(v[:,0]))==60
        cells.append([*key,*v[:,1:4].mean(0),v[:,4].sum()])
    assert len(tests)==family+1
    for f,r in [('tests',tests),('cells',cells),('pairs',pairs)]:write(q/(f+'.csv'),r)
if __name__=='__main__':
    import sys
    audit('--guard' in sys.argv)
