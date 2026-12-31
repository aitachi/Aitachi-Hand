from engine import *
from screen import tasks
groups=[(.04,pen,lr) for sep in (0,1) for pen in (0.,1.) for lr in (.0007,.002)]
def fee(s):
    marker='return net(t.cat((x, a), 2))'
    assert s.count(marker)==1
    return s.replace('def q(net, x, a):','split_fee=arms([0.]*4+[1.]*4)\ndef q(net, x, a):').replace(marker,marker+' - split_fee*x[:,:,5:6]*(1+a)*.5')
def run():
    assert Path('r1/review.md').exists()
    lock('r2',['plan2.md','fee.py','engine.py','screen.py','../joint/train.py','r1/review.md'])
    for alg,seed in [('sac',8210000),('td3',8220000)]:
        g=prepare(groups,20,seed,12,fee,alg)
        train(g,seed,'r2/'+alg)
        scores=[]
        for j,task in enumerate(['valid']+tasks):
            rule=lambda x:(x[:,:,3:4]*x[:,:,4:5]*g['arms']([.5,1.]*4)).clamp(0,1)
            scores.append([evaluate(g,task,fn,seed+1000000+j,3000) for fn in ['net',rule]])
        np.save(f'r2/{alg}.npy',np.array(scores))
        del g
if __name__=='__main__':run()
