from engine import *
groups=[(a,1.,.002) for a in [0.,.0025,.005,.01,.02,.04,.08,.16]]
tasks=['source','shock','delay','reverse','lag1','inertia','inventory']
prices=[.02,.05,.09,.14,.19,.25,.31,.37]
def run():
    lock('r1',['plan1.md','screen.py','engine.py','../joint/train.py'])
    for u in [4,12]:
        g=prepare(groups,10,8101000,u)
        train(g,8101000,f'r1/sac{u}')
        scores=[]
        for j,task in enumerate(tasks+prices):
            g['fixed']=None if j<7 else task
            scores.append([evaluate(g,task if j<7 else 'source',rule,9101000+min(j,7),2000) for rule in ['net',lambda x:(.5*x[:,:,3:4]*x[:,:,4:5]).clamp(0,1)]])
        np.save(f'r1/eval{u}.npy',np.array(scores))
        del g
if __name__=='__main__':run()
