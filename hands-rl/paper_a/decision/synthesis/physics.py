"""Batched transitions with a NumPy reference call path."""
def pendulum(x,v,a,xp):
    u=a.clip(-2,2)
    cost=((x+3.141592653589793)%(2*3.141592653589793)-3.141592653589793)**2+.1*v**2+.001*u**2
    v=(v+.05*(15*xp.sin(x)+3*u)).clip(-8,8)
    return x+.05*v,v,cost

def cart(x,v,h,w,right,xp):
    c=xp.cos(h)
    s=xp.sin(h)
    a=(20.*right-10+.05*w*w*s)/1.1
    b=(9.8*s-c*a)/(.5*(4/3-.1*c*c/1.1))
    return x+.02*v,v+.02*(a-.05*b*c/1.1),h+.02*w,w+.02*b

if __name__=='__main__':
    import gymnasium as gym,numpy as np
    rng=np.random.default_rng(81339)
    for k in ['Pendulum-v1','CartPole-v1']:
        e=gym.make(k).unwrapped
        e.reset(seed=79)
        errors=[]
        for i in range(1000):
            if k.startswith("P"):
                x,v=rng.uniform([-3,-7],[3,7])
                a=rng.uniform(-2,2)
                e.state=np.array([x,v])
                _,r,*_=e.step(np.array([a]))
                expected=pendulum(x,v,np.float64(a),np)
                errors.append(np.abs(np.array(expected)-np.r_[e.state,-r]).max())
            else:
                state=rng.uniform(-1,1,4)*[1,2,.15,2]
                e.state=state.copy()
                a=int(rng.integers(2))
                expected=cart(*state,a,np)
                e.step(a)
                errors.append(np.abs(np.array(expected)-e.state).max())
        print(gym.__version__,k,max(errors))
        assert max(errors)<1e-10
        e.close()
