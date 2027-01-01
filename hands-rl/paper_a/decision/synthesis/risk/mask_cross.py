"""Exploratory recombination, only for the unchanged full-input controller family."""
import csv,numpy as np
from tail_audit import score
a=np.load('antfresh/evaluation.npz')
b=np.load('antmask/antfresh_paid.npz')
np.testing.assert_array_equal(a['pairs'],b['pairs'])
rows=[['control','calibration','test','mean','tail']]
for h,name in [(1,'uniform'),(5,'H30')]:
    for i,z in enumerate([a,b]):
        diff=z['act'][:,:,0]-z['act'][:,:,h]
        for j,y in enumerate([a,b]):
            u=(score(y['test'],1)+score(y['test'],2))/2
            g=u[:,:,:,1]-u[:,:,:,0]
            d=(diff[None,...,None]*g[:,None]).mean((0,1,2,3))
            rows.append([name,11+i,11+j,*d])
            print(name,i,j,d)
with open('antmask/cross.csv','w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
