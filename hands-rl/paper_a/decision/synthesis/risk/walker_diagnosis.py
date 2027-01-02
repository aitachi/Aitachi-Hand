"""Post-test descriptive decomposition, no new fitting or policy selection."""
from walker_stats import *
def summarize(y,idx,p):
    act=y[np.arange(len(y)),idx]
    v=act-y[:,0]
    paid=idx>0
    return [len(y),int(sum(paid)),int(sum((v>p)&paid)),np.mean(v),np.mean(paid)*p,np.mean(v-p*paid),
            np.mean(np.maximum(0,np.max(y[:,1:],axis=1)-y[:,0]-p)),np.mean(idx==1)]
def run():
    rows=[['lag','set','price','n','paid','net_positive','physical_change','bill','net_change','clairvoyant_upper','first_order_fraction']]
    for lag in range(2):
        for b in [2,3,4]:
            for p,c in enumerate(prices):
                data=[];chosen=[]
                for f in range(3):
                    d=readfit(lag,f)
                    w=d['w'][p,d['selected'][p,0],0]
                    if b==2:x,y=bank(lag,b,f)
                    else:x,y=[np.stack(v) for v in zip(*(raw(lag,b,0,i,f) for i in range(3)))]
                    idx=slowstop(w,x)
                    if b!=2:
                        saved=np.load(root/f'choices{2*lag+b-3}.npz')['index']
                        np.testing.assert_array_equal(idx,saved[f::3,p,0])
                    data.append(y.reshape(-1,y.shape[-1]))
                    chosen.append(idx.flatten())
                metrics=summarize(np.concatenate(data),np.concatenate(chosen),c)
                rows.append([lag,['val','clean','shock'][b-2],c,*metrics])
                if p==0:print(lag,b,np.round(metrics,5))
    write('diagnosis',rows)
if __name__=='__main__':run()
