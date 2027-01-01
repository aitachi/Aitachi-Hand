import deadline
from jack import *
root=Path('replica')
groups=['plain','weighted']
paths={a:[Path('../../../dva/repeat')/f'{a}_hopper_ppo_{m}_weights.npz' for m in range(38110,38122)] for a in groups}
if __name__=='__main__':
    files=[Path(f) for f in ('replica.md','replica.py','jack.py','allocate.py','world.py','exchange.py','deadline.py','data/walker_ppo.npz','data/ant_ppo.npz')]+sum(paths.values(),[])
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    assert len(set(lock[p.as_posix()] for p in sum(paths.values(),[])))==24
    if not root.exists():
        root.mkdir()
        (root/'lock.json').write_text(json.dumps(lock))
    assert json.loads((root/'lock.json').read_text())==lock
    pairs=design('hopper','ppo')
    np.testing.assert_array_equal(pairs,np.load('jack/hopper_ppo.npz')['pairs'])
    for b in range(4):
        for a in groups:
            dest=root/f'{a}{b}.npz'
            if dest.exists():continue
            seed=136000000+1000*b
            deadline.motors=paths[a]
            e=deadline.agent(b)
            bank=np.stack([run(e,seed+l,60,pairs) for l in range(4)])
            choices=[[choose(x,pairs) for x in l] for l in bank]
            n,act,stats=[np.stack([[r[h] for r in l] for l in choices]) for h in range(3)]
            test=np.stack([run(e,seed+10+l,200,pairs) for l in range(2)])
            e.close()
            np.savez_compressed(dest,seed=seed,pairs=pairs,bank=bank,n=n,act=act,stats=stats,test=test)
            print(a,b,flush=True)
