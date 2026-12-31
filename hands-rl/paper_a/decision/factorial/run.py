"""Apply minimal factorial substitutions to the pinned A165 implementation."""
from pathlib import Path
import hashlib,json,sys
src=Path("../joint/train.py").read_text()
assert hashlib.sha256(src.encode()).hexdigest()==Path("../joint/r20/source.txt").read_text()
cfg=json.loads(Path("../joint/r20/plan.json").read_text())
cfg.update(seeds=10,algs=["sac"],reason="A166 factorial at fixed learning rate")
sys.argv=['train.py','1',json.dumps(cfg)]
for a,b in [('D = "cuda"','D = "cpu"'),('t.set_num_threads(1)','t.set_num_threads(2)'),('t.cuda.synchronize()','pass'),('lr = arms([0.0007, 0.002, 0.0007, 0.002])','lr = arms([.002]*4)\nactor_gate=arms([0.,1.,0.,1.])'),('treat * (curvature','actor_gate * (curvature'),('830000 + r * 100','3166910')]:
 assert src.count(a)==1,a
 src=src.replace(a,b)
Path('lock.json').open('x').write(json.dumps({k:hashlib.sha256(Path(k).read_text().encode()).hexdigest() for k in ['run.py','plan.md','../joint/train.py']}))
exec(compile(src,"A166","exec"))

