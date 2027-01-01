from ant_train import *
import ant_train
q=Path('antmask')
class MaskContact(gym.ObservationWrapper):
    def observation(self,x):
        assert x.shape==(105,)
        y=x.copy()
        y[27:]=0
        return y

def factory():
    return Monitor(MaskContact(gym.make('Ant-v5')))

if __name__=='__main__':
    paths=[Path(k) for k in ['antmask.md','mask_train.py','ant_train.py','ant_eval.py','exchange.py','world.py','jack.py','allocate.py']]+sorted(Path('antfresh').glob('motor*.npz'))
    lock={p.as_posix():hashlib.sha256(p.read_bytes() if p.suffix=='.npz' else p.read_text(encoding='utf8').encode()).hexdigest() for p in paths}
    if not q.exists():
        q.mkdir()
        (q/'lock.json').write_text(json.dumps(lock))
        (q/'versions.json').write_text(json.dumps(dict(torch=torch.__version__,sb3=sb.__version__,gym=gym.__version__,gpu=torch.cuda.get_device_name())))
    assert json.loads((q/'lock.json').read_text())==lock
    assert json.loads((q/'versions.json').read_text())==json.loads(Path('antfresh/versions.json').read_text())
    # Change only the environment factory and archive destination in the original training function.
    ant_train.q=q
    ant_train.DummyVecEnv=lambda factories:DummyVecEnv([factory]*len(factories))
    for seed in range(48210,48213):
        train(seed)
        assert not np.load(q/f'motor{seed}.npz')['mean'][27:].any()
