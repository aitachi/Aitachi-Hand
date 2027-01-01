"""Audit the observation intervention, controller identity and fixed starts."""
from mask_train import MaskContact
import torch,numpy as np,gymnasium as gym
from stable_baselines3 import PPO
from pathlib import Path
from ant_eval import custom
q=Path('antmask')
plain=gym.make('Ant-v5')
masked=MaskContact(gym.make('Ant-v5'))
rng=np.random.default_rng(151599999)
for i in range(100):
    x,_=plain.reset(seed=i)
    y,_=masked.reset(seed=i)
    for j in range(16):
        np.testing.assert_array_equal(y[:27],x[:27])
        assert not y[27:].any()
        a=rng.uniform(-1,1,8)
        x,u,t,c,_=plain.step(a)
        y,v,r,d,_=masked.step(a)
        assert (u,t,c)==(v,r,d)
        if t or c:break
model=PPO('MlpPolicy',plain,n_steps=128,batch_size=64,device='cpu',policy_kwargs=dict(net_arch=[128,128]))
err=[]
for family in ('antfresh','antmask'):
    motors=[dict(np.load(Path(family)/f'motor{s}.npz')) for s in range(48210,48213)]
    e=custom(motors)
    obs=rng.normal(size=(3,800,27)).astype('f')
    grants=rng.integers(2,size=(3,800,1)).astype('f')
    a=e.act(torch.tensor(obs,device='cuda'),torch.tensor(grants,device='cuda'),13).cpu().numpy()
    for j,m in enumerate(motors):
        model.policy.load_state_dict({key:torch.from_numpy(m[key]) for key in model.policy.state_dict()})
        def norm(x):return np.clip((x-m['mean'])/np.sqrt(m['var']+1e-8),-10,10).astype('f')
        x=norm(np.pad(obs[j],((0,0),(0,78))))
        x[:,13:27]*=grants[j]
        err.append(abs(a[j]-model.predict(x,deterministic=True)[0]).max())
        saved=np.load(q/f'standard{j}.npz')['first']
        inputs=[]
        labels=[0,1,3] if family=='antfresh' else [2,4]
        for i in range(100):
            x,_=plain.reset(seed=151000000+1000*j+i)
            for col in labels:
                y=x.copy()
                if col:y[27:]=0.
                if col>=3:y[13:27]=m['mean'][13:27]
                inputs.append(norm(y))
        actual=model.predict(np.stack(inputs),deterministic=True)[0]
        err.append(abs(saved[:,labels].reshape(-1,8)-actual).max())
    e.close()
assert max(err)<3e-5
print('PASS reward equivalence under fixed actions, SB3 max action error',max(err))
