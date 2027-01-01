from jack import *
import world
root=Path('antfresh')
def standard(z,j):
    layers=[(z[key+'.weight'],z[key+'.bias']) for key in ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']]
    mu=z['mean']
    sd=np.sqrt(z['var']+1e-8)
    def actor(x):
        y=np.clip((x-mu)/sd,-10,10).astype('f')
        for h,(w,b) in enumerate(layers):
            y=y@w.T+b
            if h<2:y=np.tanh(y)
        return np.clip(y,-1,1)
    env=gym.make('Ant-v5')
    assert env.observation_space.shape==(105,) and env.unwrapped.model.nv==14
    results=[]
    for r in range(32):
        modes=[]
        for zero in [False,True]:
            obs,_=env.reset(seed=141000000+1000*j+r)
            total=sensitivity=0.
            for step in range(1,1001):
                alt=obs.copy()
                alt[27:]=0
                a=actor(alt if zero else obs)
                if not zero:sensitivity+=float(np.mean((a-actor(alt))**2))
                obs,reward,term,trunc,_=env.step(a)
                total+=reward
                if term or trunc:break
            modes.append((total,step,sensitivity/step))
        results.append(modes)
    env.close()
    return np.array(results)

def custom(weights):
    e=World('ant','ppo')
    mu=gpu(np.stack([w['mean'] for w in weights]))[:,None]
    sd=gpu(np.sqrt(np.stack([w['var'] for w in weights])+1e-8))[:,None]
    layers=[]
    for key in ('mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net'):
        layers.append((gpu(np.stack([w[key+'.weight'] for w in weights])).transpose(1,2),gpu(np.stack([w[key+'.bias'] for w in weights]))[:,None]))
    def actor(obs,d,offset):
        assert offset==13 and obs.shape[-1]==27
        x=((t.nn.functional.pad(obs,(0,78))-mu)/sd).clamp(-10,10)
        x[:,:,13:27]*=d
        for h,(w,b) in enumerate(layers):
            x=x@w+b
            if h<2:x=x.tanh()
        return x.clamp(-1,1)
    e.act=actor
    return e

if __name__=='__main__':
    files=[root/f'motor{s}.npz' for s in range(48210,48213)]+[Path('ant_eval.py'),Path('data/hopper_ppo.npz'),Path('data/walker_ppo.npz')]
    lock={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in files}
    path=root/'evaluation.json'
    if not path.exists():path.write_text(json.dumps(lock))
    assert json.loads(path.read_text())==lock
    weights=[dict(np.load(f)) for f in files[:3]]
    assert not (root/'evaluation.npz').exists()
    standard_data=np.stack([standard(w,j) for j,w in enumerate(weights)])
    print('standard',standard_data.mean(1),flush=True)
    e=custom(weights)
    pairs=design('ant','ppo')
    seed=141500000
    bank=np.stack([run(e,seed+l,60,pairs) for l in range(4)])
    decisions=[[choose(b,pairs) for b in a] for a in bank]
    n,act,stats=[np.stack([[r[h] for r in a] for a in decisions]) for h in range(3)]
    test=np.stack([run(e,seed+10+l,200,pairs) for l in range(2)])
    e.close()
    np.savez_compressed(root/'evaluation.npz',standard=standard_data,pairs=pairs,bank=bank,n=n,act=act,stats=stats,test=test)
