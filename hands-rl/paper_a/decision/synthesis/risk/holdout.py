"""Consume completed frozen models only. This process never starts training."""
from eval import *
import time
lock={k:digest(k) for k in ['world.py','train.py','evaluation.md','eval.py']}
if not Path('tests').exists():
    Path('tests').mkdir()
    Path('tests/lock.json').write_text(json.dumps(lock))
assert json.loads(Path('tests/lock.json').read_text())==lock
for k in TASKS:
    for alg in ALGS:
        start=time.time()
        while not Path('data/'+k+'_'+alg+'.json').exists():
            if time.time()-start>600:
                raise TimeoutError('No complete model, stop and inspect')
            time.sleep(5)
        evaluate(k,alg)
