import sys, json, time
from learn import experiment, Path

cfg = json.load(open("lock.json"))["cfg"]
variants = [
    cfg,
    [0, 1, 0.0015, 0, 1],
    [0, 0, 0.0015, 0.15, 1],
    [0.25, 1, 0.0015, 0.15, 1],
    [1, 0, 0.01, 0, 1],
]
for j in map(int, sys.argv[1:]):
    p = Path("pair%02d.json" % j)
    start = time.time()
    z = [experiment(31600000 + 12 * j, c, True) for c in variants]
    p.write_text(json.dumps(z))
    print(j, time.time() - start, flush=True)
