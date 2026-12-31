import json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import t
def save(file,rows):
    with open(file,"w",newline="") as f:csv.writer(f,lineterminator="\n").writerows(rows)
def main():
    for folder in ['data','tests']:
        for k,v in json.loads(Path(folder+'/lock.json').read_text()).items():
            assert hashlib.sha256(Path(k).read_text().encode()).hexdigest()==v
    rows=[['task','algorithm','reference','endpoint','difference','lo','hi','wins']]
    pairs=[['task','algorithm','seed','method','price','mean','lower10','bill','orders']]
    details=[['task','algorithm','method','mean','lower10','bill','orders']]
    outcomes=[]
    for task in ['hopper','walker','ant']:
        for alg in ['ppo','sac','td3']:
            p=task+'_'+alg
            z=np.load('tests/'+p+'.npz')
            meta=json.loads(Path('data/'+p+'.json').read_text())
            assert meta['steps']==602112
            assert meta['updates']=={'ppo':441,'sac':588,'td3':294}[alg]
            val=z['val'][...,0].astype(float)
            assert np.array_equal(z['pick'],(val.mean(-1)+np.sort(val,axis=-1)[:,:,:20].mean(-1)).argmax(1))
            a=z['results'].astype(float)
            assert a.shape==(3,3,4,400,4)
            y=a[...,0]
            score=np.stack([y.mean(-1),np.sort(y,axis=-1)[...,:40].mean(-1),a[...,1].mean(-1),a[...,2].mean(-1)],-1)
            for j,method in enumerate(['neural','mean','risk','rule']):
                details.append([task,alg,method,*score[:,:,j].mean((0,1))])
                for s in range(3):
                    for l in range(3):pairs.append([task,alg,38100+s,method,l+1,*score[l,s,j]])
            success=True
            for ref,k in [('mean',1),('rule',3)]:
                delta=score[:,:,2].mean(0)-score[:,:,k].mean(0)
                for i,label in enumerate(['mean','lower10']):
                    x=delta[:,i]
                    w=t.ppf(1-.025/36,2)*x.std(ddof=1)/np.sqrt(3)
                    rows.append([task,alg,ref,label,x.mean(),x.mean()-w,x.mean()+w,int((x>0).sum())])
                    success=success and x.mean()>w
            outcomes.append(success)
            print(task,alg,'risk minus [mean,rule] on mean,tail:',np.round([r[4] for r in rows[-4:]],4),'picks',z['pick'])
    save('contrasts.csv',rows);save('metrics.csv',details);save('pairs.csv',pairs)
    print('Joint wins',sum(outcomes),'positive marginal LBs',sum(r[5]>0 for r in rows[1:]))
if __name__=='__main__':main()
