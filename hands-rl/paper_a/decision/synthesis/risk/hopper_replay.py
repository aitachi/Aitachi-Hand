"""Replay one target block per condition with unavailable velocity entries overwritten."""
import hopper as h
from hopper import t,np,out,gpu
@t.no_grad()
def probe(c):
    m=np.load(out/f'model{c}.npz')
    f=([gpu(m['free']),gpu(m['delayed'])],gpu(m['w']),m['z'],m['cut'])
    b=3
    ref=np.load(out/f'test{c}{b}.npz')
    observe=h.observe
    paid=gpu(ref['orders'].reshape(3,-1,16)).bool()
    def masked(e,j,eps):
        q,v=observe(e,j,eps)
        # Replace every withheld velocity for the policy without touching the physical state.
        return q,t.where(paid[:,:,j:j+1],v,t.full_like(v,-8.875))
    h.observe=masked
    try:
        got=h.evaluate(c,b,.20*(c%2),c//2,f,m['choice'])
    finally:h.observe=observe
    for k,value in got.items():np.testing.assert_array_equal(value,ref[k])
    print('unpaid input intervention invariant',c,flush=True)
if __name__=='__main__':
    h.lock()
    for c in range(4):probe(c)
