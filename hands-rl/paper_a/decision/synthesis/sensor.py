from engine import *
import physics
families=['pendulum','cart']
algorithms=['ppo','sac','td3']
groups=[(.04,b,l) for b in [0.,1.,.25,0.] for l in [.0007,.002]]
settings=['nominal','expensive','fast']
def change(s):
    a=s.index('@t.no_grad()\ndef rollout')
    b=s.index('    mask = t.ones_like(rew)')
    return s[:a]+"""import physics
@t.no_grad()
def rollout(n,task,rule=None):
    x=.05*(2*uni(n)-1)
    v=.05*(2*uni(n)-1)
    h=(.3 if pend else .05)*(2*uni(n)-1)
    vel=(1 if pend else .65)*(2*uni(n)-1)*(1.6 if task=='fast' else 1.)
    live=t.ones_like(x)
    prev=x*0
    data=[];cost=0;total=0
    global receipt,alive
    ds=[];ms=[]
    for j in range(H):
        price=(.01+.09*uni(n))*(2 if task=='expensive' else 1.)
        z=(0*x if pend else x)*4
        state=t.cat((z,z.abs(),h*3,h.abs()*3,prev,price,t.full_like(x,(H-j)/H)),2)
        lp=0*x
        if rule is None:
            if alg=='td3':a=(act(state,True)+.2*rand(n)).clamp(-1,1)
            else:a,lp=act(state)
        elif rule=='net':a=act(state,True)
        else:a=2*rule(state)-1
        p=.5*(a+1)
        d=(uni(n)<p).float()*live
        ds.append(d);ms.append(live)
        fee=price*d
        if pend:
            torque=-6*h-2*d*vel
            h,vel,c=physics.pendulum(h,vel,torque,t)
            loss=c+fee
        else:
            right=(h+.22*d*vel+.015*x+.025*d*v>0).float()
            x,v,h,vel=physics.cart(x,v,h,vel,right,t)
            loss=live*(8*h.square()+.02*vel.square()+.02*x.square())+(1-live)+fee
            live=live*((x.abs()<=2.4)&(h.abs()<=.20943951023931953)).float()
            x=x*live;v=v*live;h=h*live;vel=vel*live
        prev=p
        data.append((state,a,-loss,lp));cost=cost+fee;total=total-loss
    receipt=t.cat(ds,1);alive=t.cat(ms,1)
    return data,total,cost

def mean(z):
    return z.mean((1,2)).sum()
def features(x):
    return t.cat((t.ones_like(x[:,:,:1]),x,x[:,:,3:4]*x[:,:,6:7],x[:,:,3:4].square()),2)
def decision(x,action):
    gap=(features(x)@beta-x[:,:,5:6]).clamp(-.3,.3)
    return -mean(treat*gap*(action+1)*.5)
def optimize(data,idx):
    global beta
    x,a,re,lp=[t.cat(z,1) for z in zip(*data)]
    rew=re
    cum=0;seq=[]
    for y in reversed(re.chunk(H,1)):
        cum=.97*cum-y
        seq.insert(0,cum)
    net=t.cat(seq,1)-receipt*x[:,:,5:6]
    p=(a+1)*.5
    f=features(x)
    keep=alive*((p>.05)&(p<.95)).float()
    ft=(keep*f).transpose(1,2)
    coef=t.linalg.solve(ft@(p*(1-p)*f)+4*t.eye(f.shape[2],device=D),ft@((p-receipt)*net))
    beta=coef if idx==0 else beta.lerp(coef,.1)
"""+s[b:]
def make(task,alg,seed):
    g=prepare(groups,20,seed,4,change,alg,H=16)
    g['pend']=task=='pendulum'
    return g
def test(g,seed):
    rule=lambda x:g['arms']([0.,1.]*4).expand_as(x[:,:,:1])
    return np.array([[evaluate(g,k,fn,seed+1000000+j,2000) for fn in ['net',rule]] for j,k in enumerate(['valid']+settings)])
def run():
    assert Path('r2/review.md').exists()
    lock('r3',['engine.py','sensor.py','physics.py','plan3.md','r2/review.md','../joint/train.py'])
    for q,task in enumerate(families):
        for j,alg in enumerate(algorithms):
            seed=10010000+q*100000+j*10000
            name=f'r3/{task}_{alg}'
            g=make(task,alg,seed)
            train(g,seed,name)
            z=test(g,seed)
            assert np.isfinite(z).all() and np.allclose(z[:,0,:2],z[:,0,6:],atol=1e-6)
            np.save(name+'.npy',z)
            del g
if __name__=='__main__':run()
