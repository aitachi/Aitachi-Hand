"""Cross-check transition kernels, prices and receipt credit independently."""
import numpy as np, gymnasium as gym, mujoco as m
from world import *
def checkmath():
    rng=np.random.default_rng(46001)
    for _ in range(1000):
        # law of total expectation on a finite latent ensemble
        p=rng.uniform(.1,.9,16)
        l0,l1=rng.standard_normal((2,16))
        c=rng.uniform(.01,.54)
        eta=rng.normal()
        f=lambda v:.5*v+5*np.maximum(v-eta,0.)
        direct=np.mean(f(l0)-f(l1+c))
        expected=np.mean((1-p)*(p/(p*(1-p)))*f(l0)+p*((p-1)/(p*(1-p)))*f(l1))
        correction=.5*c+5*np.mean(np.maximum(l1+c-eta,0)-np.maximum(l1-eta,0))
        np.testing.assert_allclose(expected-correction,direct,atol=1e-12)
        h=rng.normal(size=(16,8))
        z=np.cumsum(h,axis=1)
        z0=np.column_stack([np.zeros(len(z)),z[:,:-1]])
        np.testing.assert_allclose((f(z)-f(z0)).sum(1),f(z[:,-1])-f(0.),atol=1e-12)
    print("PASS 1000 hinge identities and telescoping recursions")
def test_physics():
    rng=np.random.default_rng(17509)
    for task in TASKS:
        e=World(task,'ppo')
        worst=0
        for j in range(30):
            e.start(1,j)
            raw=e.x.copy()
            e.obs(0)
            pos=e.o.clone()
            a=e.act(pos,t.zeros((3,1,1),device=D),e.k)
            pos[:,:,e.k:]+=2.
            np.testing.assert_allclose(a.cpu(),e.act(pos,t.zeros((3,1,1),device=D),e.k).cpu(),atol=1e-6)
            e.transition(0,0.)
            for s in range(3):
                e.env.reset(seed=j)
                e.env.set_state(raw[s,1:1+e.m.nq],raw[s,1+e.m.nq:])
                e.env.step(a.cpu().numpy()[s,0])
                actual=np.r_[e.env.data.qpos,e.env.data.qvel]
                worst=max(worst,abs(actual-e.x[s,1:]).max())
        e.close()
        print(task,'max abs discrepancy',worst)
        assert worst<1e-5
if __name__=='__main__':
    checkmath()
    test_physics()
