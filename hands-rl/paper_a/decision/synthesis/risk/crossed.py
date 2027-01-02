from ant_eval import custom
from jack import *
root=Path('crossed')
if __name__=='__main__':
    files=[Path(f) for f in ('crossed.md','crossed.py','ant_eval.py','exchange.py','world.py','jack.py','allocate.py','data/hopper_ppo.npz','data/walker_ppo.npz')]+sorted(Path('antfresh').glob('motor*.npz'))
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    if not root.exists():
        root.mkdir()
        (root/'lock.json').write_text(json.dumps(lock))
    assert json.loads((root/'lock.json').read_text())==lock
    weights=[dict(np.load(f)) for f in files[-3:]]
    e=custom(weights)
    pairs=design('ant','ppo')
    assert pairs.shape[0]==14
    for kind,offset,n in [('cal',0,60),('test',100,200)]:
        for b in range(12):
            dest=root/f'{kind}{b:02d}.npz'
            if dest.exists():continue
            seed=162610000+offset+b
            x=run(e,seed,n,pairs)
            extra={}
            if not offset:
                choices=[choose(y,pairs) for y in x]
                extra=dict(zip(('n','act','stats'),map(np.stack,zip(*choices))))
            np.savez_compressed(dest,seed=seed,pairs=pairs,x=x,**extra)
            print(kind,b,flush=True)
    e.close()
