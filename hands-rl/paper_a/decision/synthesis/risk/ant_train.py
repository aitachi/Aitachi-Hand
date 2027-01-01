"""Single locked Ant replication. Launch from synthesis/risk."""
from pathlib import Path
import time,json,hashlib
import gymnasium as gym
import numpy as np
import torch
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
q=Path('antfresh')
torch.set_num_threads(1)

class Trace(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%32768==0 or self.num_timesteps==600064:
            buf=self.model.ep_info_buffer
            avg=np.mean([r['r'] for r in buf]) if buf else np.nan
            self.rows.append((self.num_timesteps,len(buf),avg,time.time()-self.start))
            print(self.seed,self.rows[-1],flush=True)
        return True

def train(seed):
    path=q/f'motor{seed}.npz'
    if path.exists():return
    v=VecNormalize(DummyVecEnv([lambda:Monitor(gym.make('Ant-v5')) for _ in range(16)]))
    model=sb.PPO('MlpPolicy',v,seed=seed,device='cuda',policy_kwargs=dict(net_arch=[128,128]),n_steps=128,batch_size=512,n_epochs=6,target_kl=.03)
    assert model.device.type=='cuda'
    trace=Trace()
    trace.rows=[]
    trace.seed=seed
    trace.start=time.time()
    model.learn(600000,callback=trace)
    assert model.num_timesteps==600064
    vals={k:t.detach().cpu().numpy() for k,t in model.policy.state_dict().items()}
    assert all(np.isfinite(v).all() for v in vals.values())
    tmp=q/f'pending{seed}.npz'
    np.savez_compressed(tmp,seed=seed,steps=model.num_timesteps,trace=trace.rows,mean=v.obs_rms.mean,var=v.obs_rms.var,**vals)
    tmp.replace(path)
    v.close()

if __name__=='__main__':
    lock={p:hashlib.sha256(Path(p).read_text(encoding='utf8').encode()).hexdigest() for p in ('antfresh.md','ant_train.py','world.py','exchange.py','jack.py','allocate.py')}
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(lock))
        (q/'versions.json').write_text(json.dumps(dict(torch=torch.__version__,sb3=sb.__version__,gym=gym.__version__,gpu=torch.cuda.get_device_name())))
    assert json.loads((q/'lock.json').read_text())==lock
    for seed in range(48210,48213):train(seed)
