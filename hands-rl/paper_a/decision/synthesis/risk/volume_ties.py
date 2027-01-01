"""Post hoc diagnostic. Collapse identical action maps, leaving the locked tests intact."""
import csv,numpy as np
from pathlib import Path
q=Path('volume')
rows=list(csv.DictReader((q/'cells.csv').open()))
rank=np.load(q/'b0.npz')['rank']
data=[['motor','rank_k','prefix_k','same_map','accept','mean_delta','tail_delta']]
for m in range(38110,38122):
    def get(name):
        x=[r for r in rows if int(r['motor'])==m and r['policy']==name and r['profile']!='3']
        assert len(x)==2 and x[0]['option']==x[1]['option']
        return int(x[0]['option']),np.mean([[float(r['mean']),float(r['tail'])] for r in x],0)
    k,y=get('rank')
    h,z=get('prefix')
    accept=get('guarded_rank')[0]
    same=np.array_equal(rank<k,np.arange(16)<h)
    data.append([m,k,h,int(same),accept,*((y-z)*(not same))])
a=np.array(data[1:])
print('same maps, accepts, distinct accepts',a[:,3].sum(),a[:,4].sum(),((1-a[:,3])*a[:,4]).sum())
print('adjusted contrasts, raw and gated',a[:,5:].mean(0),(a[:,5:]*a[:,4:5]).mean(0))
with (q/'ties.csv').open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(data)
