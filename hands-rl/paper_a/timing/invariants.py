import trial as m
import torch as t

z = m.data(23480000, [6, 7, 8], 256, True)
x, h, y, s, d, task, event = z
for a in [y, s]:
    assert t.equal(a[d == 1, 0], a[d == 1, 1])
    assert t.equal(a[d == 1, 2], a[d == 1, 3])
assert t.equal(h[d > 0, 0], h[d > 0, 1])
assert (h[d == 0, 0] != h[d == 0, 1]).any()
cfg = [2, 10, 2, 1, 0, 1, 1, 0.25]
tr = m.data(23480004, range(4), 256)
fake = (x, h, 1 - y, 1 - s, d, task + 1, event + 1)
for mode in ["greedy", "joint"]:
    p, q = m.train(tr, z, fake, cfg, mode)
    assert t.equal(p, q)
    assert (q[d == 1] % 2 == 0).all()
print("PASS expiry / pending sensor / no test-label or event access")
