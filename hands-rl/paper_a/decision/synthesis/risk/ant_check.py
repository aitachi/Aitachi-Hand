"""Compare archived actors to the original SB3 inference path on fixed inputs."""
from ant_eval import custom,root
import numpy as np,torch,gymnasium as gym
from stable_baselines3 import PPO
weights=[dict(np.load(root/f'motor{s}.npz')) for s in range(48210,48213)]
e=custom(weights)
env=gym.make('Ant-v5')
assert env.unwrapped.observation_structure['cfrc_ext']==78
model=PPO('MlpPolicy',env,n_steps=128,batch_size=64,device='cpu',policy_kwargs=dict(net_arch=[128,128]))
rng=np.random.default_rng(141599999)
states=rng.normal(size=(3,800,27)).astype('f')
delivery=rng.integers(2,size=(3,800,1)).astype('f')
custom_actions=e.act(torch.tensor(states,device='cuda'),torch.tensor(delivery,device='cuda'),13).cpu().numpy()
for i,w in enumerate(weights):
    model.policy.load_state_dict({k:torch.from_numpy(w[k]) for k in model.policy.state_dict()})
    x=np.pad(states[i],((0,0),(0,78))).astype(float)
    u=np.clip((x-w['mean'])/np.sqrt(w['var']+1e-8),-10,10).astype('f')
    u[:,13:27]*=delivery[i]
    action=model.predict(u,deterministic=True)[0]
    print('max discrepancy',i,np.max(abs(action-custom_actions[i])))
    np.testing.assert_allclose(action,custom_actions[i],atol=3e-5,rtol=1e-5)
env.close()
e.close()
