from exchange import *
from allocate import decide
folder=Path('allocation')
if __name__=='__main__':
    files=[Path(f) for f in ('allocation.md','allocation.py','allocate.py','world.py','exchange.py')]+sorted(Path('data').glob('*.npz'))
    lock={f.as_posix():hashlib.sha256(f.read_bytes() if f.suffix=='.npz' else f.read_text(encoding='utf8').encode()).hexdigest() for f in files}
    if not folder.exists():
        folder.mkdir()
        (folder/'lock.json').write_text(json.dumps(lock))
    assert json.loads((folder/'lock.json').read_text())==lock
    for i,k in enumerate(TASKS):
        for j,a in enumerate(ALGS):
            name=k+'_'+a
            dest=folder/(name+'.npz')
            if dest.exists():continue
            pairs=design(k,a)
            np.testing.assert_array_equal(pairs,np.load('exchange/'+name+'.npz')['pairs'])
            seed=112800000+100000*i+10000*j
            e=World(k,a)
            assert e.hashes==json.loads(Path('data/'+name+'.json').read_text())['motor']
            bank=np.stack([run(e,seed+l,60,pairs) for l in range(4)])
            choices=np.array([[decide(x,pairs) for x in b] for b in bank])
            test=run(e,seed+10,300,pairs)
            e.close()
            np.savez_compressed(dest,seed=seed,pairs=pairs,bank=bank,n=choices[:,:,0],act=choices[:,:,1],test=test)
            print(name,len(pairs),flush=True)
