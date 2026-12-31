from sensor import *
from stats1 import save,ci
names=['plain','full','sham','cost','early','cheap']
def alter(s):
    s=change(s)
    s=s.replace('    coef=t.linalg.solve','''    independent=(uni(p.shape[1])<p).float()
    alternative=t.where(arms([0.,0.,0.,0.,1.,1.,0.,0.])>0,independent,receipt)
    coef=t.linalg.solve''').replace('ft@((p-receipt)*net)','ft@((p-alternative)*net)').replace('    beta=coef if','    coef=coef*arms([1.,1.,1.,1.,1.,1.,0.,0.])\n    beta=coef if')
    assert 'p-alternative' in s and 'coef=coef*' in s
    return s
def model(task,seed):
    groups=[(.04,b,l) for b in [0.,1.,1.,1.] for l in (.0007,.002)]
    g=prepare(groups,30,seed,4,alter,'sac',H=16)
    g['pend']=task=='pendulum'
    return g
def trial(g,seed):
    early=lambda x:(x[:,:,6:7]>g['arms']([.75,.5]*4)).float()
    cheap=lambda x:(x[:,:,5:6]<=g['arms']([.035,.065]*4)).float()
    return np.array([[evaluate(g,k,fn,seed+2000000+j,2000) for fn in ['net',early,cheap]] for j,k in enumerate(['valid']+settings)])
def run():
    assert Path('r3/review.md').exists()
    lock('r4',['plan4.md','engine.py','repeat.py','sensor.py','physics.py','r3/review.md','../joint/train.py'])
    for j,task in enumerate(families):
        seed=13321000+100000*j
        g=model(task,seed)
        train(g,seed,'r4/'+task)
        z=trial(g,seed)
        assert np.isfinite(z).all()
        np.save('r4/'+task+'.npy',z)
        del g
if __name__=='__main__':run()
