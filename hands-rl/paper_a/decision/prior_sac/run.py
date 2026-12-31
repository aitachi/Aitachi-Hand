"""One factorial SAC run using the immutable A165 simulator."""
from pathlib import Path
import hashlib,json,sys
from textwrap import dedent
def digest(k):
    return hashlib.sha256(Path(k).read_text().encode()).hexdigest()
def source():
    assert digest("../joint/train.py")==Path("../joint/r20/source.txt").read_text()
    s=Path("../joint/train.py").read_text()
    for a,b in [
        ('K = S * 4','K = S * 8'),
        ('.repeat(4,', '.repeat(8,'),
        ('                            4, 1, 1','                            8, 1, 1'),
        ('treat = arms([0.0, 0.0, 1.0, 1.0])','treat = arms([0.,0.,1.,1.]*2)\nprior = arms([0.]*4+[1.]*4)'),
        ('lr = arms([0.0007, 0.002, 0.0007, 0.002])','lr = arms([0.0007, 0.002]*4)'),
        ('mu = pi(x)','p = (.5*x[:,:,3:4]*x[:,:,4:5]).clamp(.03,.97)\n    mu = pi(x) + prior*(2*p-1).atanh()'),
        ('rew = rew + treat * weight','rew = rew + 0 * weight'),
        ('830000 + r * 100','7136710')]:
        assert a in s,a
        s=s.replace(a,b)
    a=s.index('    # Structural reference')
    b=s.index('    for j, task in enumerate(rows)',a)
    return s[:a]+"""    ref = {}
    def oracle(z):
        return (arms([.5,1.]*4)*z[:,:,3:4]*z[:,:,4:5]).clamp(0,1)
"""+s[b:]
if __name__=='__main__':
    src=source()
    cfg=json.loads(Path("../joint/r20/plan.json").read_text())
    cfg.update(seeds=20,algs=["sac"],reason="A167 prior by actor factorial, no reward correction")
    sys.argv=['train.py','1',json.dumps(cfg)]
    with Path('lock.json').open('x') as f:
        json.dump({k:digest(k) for k in ['run.py','plan.md','../joint/train.py']},f)
    exec(compile(src,'A167','exec'))

