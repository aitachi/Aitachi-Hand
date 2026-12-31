from pathlib import Path
import numpy as np, gymnasium as gym, mujoco as mj, mujoco.rollout as mr
import torch as t, hashlib
from torch.nn.functional import relu
ROOT=Path('../../../dva/runs')
TASKS=['hopper','walker','ant']
ALGS=['ppo','sac','td3']
D='cuda'
H=16
t.set_num_threads(1)
def gpu(x):
    return t.as_tensor(x,device=D,dtype=t.float32)
def motor(task,alg):
    paths=[ROOT/f'{task}_{alg}_{38100+j}_weights.npz' for j in range(3)]
    z=[np.load(f) for f in paths]
    def stack(k):
        return gpu(np.stack([a[k] for a in z]))
    mean=stack('mean')[:,None,:]
    std=(stack('var')[:,None,:]+1e-8).sqrt()
    keys={'ppo':['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net'],'sac':['latent_pi.0','latent_pi.2','mu'],'td3':['mu.0','mu.2','mu.4']}[alg]
    layers=[(stack(k+'.weight').transpose(1,2),stack(k+'.bias')[:,None,:]) for k in keys]
    def act(obs,d,offset):
        if task=='ant':
            obs=t.nn.functional.pad(obs,(0,mean.shape[-1]-obs.shape[-1]))
        o=((obs-mean)/std).clamp(-10,10)
        o[:,:,offset:offset+(14 if task=='ant' else obs.shape[2]-offset)]*=d
        for i,(w,b) in enumerate(layers):
            o=t.bmm(o,w)+b
            if i<2:o=o.tanh() if alg=='ppo' else relu(o)
        return o.clamp(-1,1) if alg=='ppo' else o.tanh()
    return act,[hashlib.sha256(f.read_bytes()).hexdigest() for f in paths]
class World:
    def __init__(self,task,alg):
        self.task=task
        self.env=gym.make(dict(hopper='Hopper',walker='Walker2d',ant='Ant')[task]+'-v5').unwrapped
        self.m=self.env.model
        self.frames=self.env.frame_skip
        self.pool=mr.Rollout(nthread=4)
        self.ds=[mj.MjData(self.m) for _ in range(4)]
        self.act,self.hashes=motor(task,alg)
    def close(self):
        self.pool.close()
        self.env.close()
    def start(self,n,seed,init=1):
        rng=np.random.default_rng(seed)
        m=self.m
        r=self.env._reset_noise_scale*init
        q=self.env.init_qpos+r*rng.uniform(-1,1,(3*n,m.nq))
        v=self.env.init_qvel+r*(rng.normal(size=(3*n,m.nv)) if self.task=='ant' else rng.uniform(-1,1,(3*n,m.nv)))
        self.x=np.ascontiguousarray(np.column_stack([np.zeros(3*n),q,v]))
        self.p=gpu(rng.uniform(.01,.18,(H,3,n,1)))
        self.coin=gpu(rng.random((H,3,n,1)))
        self.n=n
    def obs(self,j,mult=1.):
        ant=self.task=='ant'
        x=gpu(self.x).view(3,self.n,-1)
        q=x[:,:,3 if ant else 2:self.m.nq+1]
        v=x[:,:,self.m.nq+1:]
        if not ant:v=v.clamp(-10,10)
        self.o=t.cat([q,v],2)
        self.k=q.shape[2]
        self.price=self.p[j]*mult
        h=q[:,:,:1]
        self.state=t.cat([h,q[:,:,1:2],q.norm(dim=2,keepdim=True),q.abs().mean(2,True),h.square(),self.price,t.full_like(h,(H-j)/H)],2)
        return self.state
    def transition(self,j,prob):
        d=(self.coin[j]<prob).float()
        a=self.act(self.o,d,self.k)
        u=np.repeat(a.cpu().numpy().reshape(3*self.n,1,-1),self.frames,axis=1).astype(np.float64)
        y,_=self.pool.rollout(self.m,self.ds,self.x,u)
        nxt=np.ascontiguousarray(y[:,-1,:])
        speed=(nxt[:,1]-self.x[:,1])/self.env.dt
        if self.task=='ant':
            healthy=(nxt[:,3]>=.2)&(nxt[:,3]<=1.)
        elif self.task=='walker':
            healthy=(nxt[:,2]>.8)&(nxt[:,2]<2)&(abs(nxt[:,3])<1)
        else:
            healthy=(nxt[:,2]>.7)&(abs(nxt[:,3])<.2)&(np.max(abs(nxt[:,3:]),1)<100)
        assert np.isfinite(nxt).all()
        self.x=nxt
        utility=gpu(np.clip(speed,-4,4)*.25-.5*(~healthy)).view(3,self.n,1)-.01*a.square().mean(2,True)
        return utility-self.price*d,d
