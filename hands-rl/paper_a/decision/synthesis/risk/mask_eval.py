from ant_eval import custom
from jack import *
root=Path('antmask')
folders=['antfresh','antmask']
conditions=['full','full_mask','mask_mask','full_lag','mask_lag']

def standard(z,j):
    layers=[[(m[key+'.weight'],m[key+'.bias']) for key in ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']] for m in z]
    mu=[m['mean'] for m in z]
    sd=[np.sqrt(m['var']+1e-8) for m in z]
    env=gym.make('Ant-v5')
    assert env.unwrapped.observation_structure==dict(skipped_qpos=2,qpos=13,qvel=14,cfrc_ext=78)
    results=np.empty((100,5,4))
    first=np.empty((100,5,8))
    for r in range(100):
        for i,method in enumerate(conditions):
            m=int(method.startswith('mask'))
            obs,_=env.reset(seed=151000000+1000*j+r)
            total=action_sq=0.
            prev=None
            for step in range(1,1001):
                x=obs.copy()
                if i:x[27:]=0.
                if i>=3:x[13:27]=prev if prev is not None else mu[m][13:27]
                prev=obs[13:27].copy()
                y=np.clip((x-mu[m])/sd[m],-10,10).astype('f')
                for h,(w,b) in enumerate(layers[m]):
                    y=y@w.T+b
                    if h<2:y=np.tanh(y)
                a=np.clip(y,-1,1)
                if step==1:first[r,i]=a
                obs,reward,term,trunc,_=env.step(a)
                total+=reward
                action_sq+=float(np.mean(a*a))
                if term or trunc:break
            results[r,i]=total,step,action_sq/step,int(term)
    env.close()
    return results,first

def archive():
    weights=[[dict(np.load(Path(f)/f'motor{seed}.npz')) for seed in range(48210,48213)] for f in folders]
    files=[Path(f)/f'motor{seed}.npz' for f in folders for seed in range(48210,48213)]+[Path(p) for p in ['mask_eval.py','data/hopper_ppo.npz','data/walker_ppo.npz']]
    lock={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in files}
    path=root/'evaluation.json'
    if not path.exists():path.write_text(json.dumps(lock))
    assert json.loads(path.read_text())==lock
    for j in range(3):
        target=root/f'standard{j}.npz'
        if target.exists():continue
        result,first=standard([w[j] for w in weights],j)
        np.savez_compressed(target,result=result,first=first)
        print(j,result.mean(0),flush=True)
    seed=151500000
    pairs=design('ant','ppo')
    for label,w in zip(folders,weights):
        dest=root/f'{label}_paid.npz'
        if dest.exists():continue
        e=custom(w)
        bank=np.stack([run(e,seed+l,60,pairs) for l in range(4)])
        choices=[[choose(x,pairs) for x in b] for b in bank]
        n,act,stats=[np.stack([[r[l] for r in a] for a in choices]) for l in range(3)]
        test=np.stack([run(e,seed+10+l,200,pairs) for l in range(2)])
        e.close()
        np.savez_compressed(dest,pairs=pairs,bank=bank,n=n,act=act,stats=stats,test=test)
        print(label,'complete',flush=True)

if __name__=='__main__':archive()
