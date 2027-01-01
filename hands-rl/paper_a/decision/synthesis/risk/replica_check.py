"""Replay a held-out test exchange from each motor using linear layers and an explicit queue."""
from world import *
from torch.nn.functional import linear
largest=0
for f in sorted(Path('replica').glob('*.npz')):
    z=np.load(f)
    b=int(f.stem[-1])
    label=f.stem[:-1]
    e=World('hopper','ppo')
    weights=[dict(np.load(Path('../../../dva/repeat')/f'{label}_hopper_ppo_{38110+3*b+m}_weights.npz')) for m in range(3)]
    def act(obs,d,offset):
        ans=[]
        for m,w in enumerate(weights):
            y=((obs[m]-gpu(w['mean']))/(gpu(w['var'])+1e-8).sqrt()).clamp(-10,10)
            y[:,offset:]*=d[m]
            for key in ['mlp_extractor.policy_net.0','mlp_extractor.policy_net.2','action_net']:
                y=linear(y,gpu(w[key+'.weight']),gpu(w[key+'.bias']))
                if key!='action_net':y=y.tanh()
            ans.append(y.clamp(-1,1))
        return t.stack(ans)
    e.act=act
    k=6
    row=z['pairs'][k]
    for l in range(2):
        e.start(200,int(z['seed'])+10+l)
        perm=list(range(16))
        if l:
            i,j=row[1:3].astype(int)
            perm[i],perm[j]=j,i
        u=np.zeros((3,200))
        for j,r in enumerate(perm):
            e.obs(j)
            now=e.o[:,:,e.k:].clone()
            if j:e.o[:,:,e.k:]=prev
            prev=now
            y,d=e.transition(j,grant if j else 0.)
            u+=(y.double()+d*e.price).cpu().numpy()[:,:,0]
            grant=(e.coin[r]<(.9 if int(row[4+l])&(1<<j) else .1)).float()
        largest=max(largest,abs(u-z['test'][l,:,k,l,:,0]).max())
    e.close()
    print(f.stem,largest)
assert largest<1e-4
