from threshold import *
def search(g,seed):
    # batch dimension is option x draw. Exactly 8 schedules are evaluated at once.
    scores=[]
    for j in range(16):
        def rule(x):
            return ((x[:,:,6:7]>(15-j)/16)&(x[:,:,5:6]<=g['arms']([.0125*i for i in range(1,9)]))).float()
        scores.append([evaluate(g,'train',rule,seed+q,294) for q in (30000,40000)])
    a=np.array(scores).transpose(1,0,2,3,4).reshape(2,128,30,3)
    pick=(a[...,0]+np.array([0.,.1])[:,None,None]*a[...,1]).argmax(1)
    return a,pick
def gridtrial(g,seed,pick):
    step=t.tensor(pick//8+1,device='cuda').reshape(60,1,1).repeat(4,1,1)
    price=t.tensor(.0125*(pick%8+1),device='cuda',dtype=t.float32).reshape(60,1,1).repeat(4,1,1)
    rule=lambda x:((x[:,:,6:7]>1-step/16)&(x[:,:,5:6]<=price)).float()
    return np.array([evaluate(g,k,rule,seed+2000000+j,2000)[:2] for j,k in enumerate(['valid']+settings+['triple'])])
if __name__=='__main__':
    assert Path('r5/review.md').exists()
    lock('r6',['plan6.md','grid.py','threshold.py','sensor.py','physics.py','engine.py','repeat.py','r5/review.md'])
    for j,task in enumerate(families):
        seed=19010000+j*100000
        g=setup_triple(task,seed)
        b,trace=learn(g,seed)
        t.save(b[:120].clone(),'r6/'+task+'.pt')
        x=evaluate_all(g,b,seed)[:,:4]
        grid,pick=search(g,seed)
        control=gridtrial(g,seed,pick)
        assert np.isfinite(x).all() and t.equal(b[:120],b[120:])
        np.savez_compressed('r6/'+task+'.npz',data=np.concatenate([x,control],1),scores=grid,pick=pick,trace=trace[:,:120])
        print(task,pick.mean(),flush=True)
        del g
