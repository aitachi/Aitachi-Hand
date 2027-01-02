"""Training parity, not only deployment parity. Run from synthesis."""
from risk.guard import m,fit,t,np
z=np.load('risk/latency/cart10.npz')
seed=int(z['seed'])
g=m['setup']('cart',seed,1)
l,aux=fit(g,seed)
for i,j in [(0,120),(180,60)]:
    np.testing.assert_array_equal(z['levels'][i:i+60],l[j:j+60].cpu().numpy())
    np.testing.assert_array_equal(z['trace'][:,i:i+60],aux['trace'][:,j:j+60])
print('Training parity OK at lambda .25 and 0, 120 coefficients sets and traces')
