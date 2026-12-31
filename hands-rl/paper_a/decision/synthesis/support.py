from grid import *
import inspect
def environment(task,seed,broad):
    g=setup_triple(task,seed)
    if broad:
        src=source[source.index("S = cfg.get"):source.index("for ai, alg")]
        src=alter(src)
        part=src[src.index('@t.no_grad()\ndef rollout'):src.index('def mean(z)')]
        assert '.09*uni(n)' in part
        exec(part.replace('.09*uni(n)','(.19 if task=="train" else .09)*uni(n)').replace("2 if task=='expensive' else 1.","2 if task=='expensive' else (3 if task=='triple' else 1.)"),g)
    return g
def tools_for(broad):
    code=inspect.getsource(search)+inspect.getsource(gridtrial)
    if broad:code=code.replace('.0125','.025')
    alt=code[code.index('def gridtrial'):].replace('gridtrial','extend').replace('<=price','<=t.where(price>='+('.2' if broad else '.1')+',1.,price)')
    d=globals().copy()
    exec(code+alt,d)
    return d['search'],d['gridtrial'],d['extend']
if __name__=='__main__':
    assert Path('r6/review.md').exists()
    lock('r7',['plan7.md','engine.py','grid.py','threshold.py','support.py','sensor.py','physics.py','repeat.py','r6/review.md'])
    for j,k in enumerate(families):
        seed=22010000+100000*j
        for broad in [0,1]:
            g=environment(k,seed,broad)
            train_grid,test,wide=tools_for(broad)
            b,trace=learn(g,seed)
            name='r7/'+k+str(broad)
            t.save(b[:120].clone(),name+'.pt')
            x=evaluate_all(g,b,seed)[:,:4]
            values,pick=train_grid(g,seed)
            f=test(g,seed,pick);w=wide(g,seed,pick)
            assert np.allclose(f[[0,1,3]],w[[0,1,3]]) and (not broad or np.allclose(f[:4],w[:4]))
            np.savez_compressed(name+'.npz',data=np.concatenate([x,f,w],1),scores=values,pick=pick,trace=trace[:,:120])
            print(name,flush=True)
            del g
