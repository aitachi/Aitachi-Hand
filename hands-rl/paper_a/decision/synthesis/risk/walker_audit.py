"""Independent backward replay with explicit row deletion checks. CPU."""
from walker_fit import *
def readfit(lag,f):
    return dict(np.load(root/f'fit{lag}{f}.npz'))
def slowstop(w,x):
    s=np.zeros(x.shape[:2],int)
    for j in reversed(range(x.shape[2])):
        s=np.where(x[:,:,j]@w[j,:-1]+w[j,-1]>0,j+1,s)
    return s
def obj(r):
    n=r.shape[-1]//10
    return (r.mean(-1)+np.partition(r,n-1,axis=-1)[...,:n].mean(-1)).mean()
def audit(lag,fold):
    d=readfit(lag,fold)
    x,y=bank(lag,1,fold)
    n=x.shape[0]*x.shape[1]
    for p,c in enumerate(prices):
        g=y[:,:,1:]-c
        base=y[:,:,:1]
        q=np.sort(y[:,:,0],axis=-1)
        j=.1*(q.shape[1]-1)
        bound=((1-j%1)*q[:,int(j)]+(j%1)*q[:,int(j)+1])[:,None,None]
        def score(r):return .75*r+2.5*np.minimum(r-bound,0)
        target=score(g)-score(base)
        np.testing.assert_allclose(target,labels(y)[p,0],atol=1e-10)
    xx=x.reshape(n,x.shape[2],-1)
    re=labels(y).reshape(12,n,x.shape[2])
    for h,reg in enumerate(regs):
        future=np.zeros((n,12))
        for j in reversed(range(x.shape[2])):
            v=xx[:,j]
            sd=v.std(0).clip(1e-6)
            xm=v.mean(0)
            Z=np.column_stack([(v-xm)/sd,np.ones(n)])
            R=n*reg*np.eye(Z.shape[1]);R[-1,-1]=0
            future[:,1::4]=0
            Y=re[:,:,j].T-future
            A=Z.T@Z+R
            B=Z.T@Y
            w=np.linalg.solve(A,B)
            pred=Z@w
            saved=d['w'][:,h,:,j,:].reshape(12,-1)
            np.testing.assert_allclose(pred,v@saved[:,:-1].T+saved[:,-1],atol=1e-7)
            hat=np.einsum('ij,ij->i',Z@np.linalg.inv(A),Z)
            pred[:,::4]-=(Y[:,::4]-pred[:,::4])*(hat/(1-hat))[:,None]
            # Keep preprocessing fixed. Re-solve the ridge system excluding a single response.
            i=(fold*61+j*17+h)%n
            leave=np.linalg.solve(A-np.outer(Z[i],Z[i]),B-np.outer(Z[i],Y[i]))
            np.testing.assert_allclose(pred[i,::4],Z[i]@leave[:,::4],atol=1e-8)
            future=np.where(pred>0,re[:,:,j].T,future)
    x,y=bank(lag,2,fold)
    for p,c in enumerate(prices):
        r=y.copy()
        r[:,:,1:]-=c
        options=[obj(r[:,:,j]) for j in range(r.shape[-1])]
        np.testing.assert_allclose(d['grid'][p],options,atol=1e-10)
        assert d['full'][p]==np.argmax(options)
        assert d['sparse'][p]==max([0]+list(range(1,len(options),2)),key=lambda j:options[j])
        for m in range(4):
            ranking=[]
            for h in range(2):
                idx=slowstop(d['w'][p,h,m],x)
                reward=np.take_along_axis(r,idx[...,None],axis=-1)[...,0]
                ranking.append(obj(reward))
            np.testing.assert_allclose(d['valid'][p,:,m],ranking,atol=1e-9)
            assert d['selected'][p,m]==np.argmax(ranking)
if __name__=='__main__':
    verify()
    for lag in range(2):
        for f in range(3):
            audit(lag,f)
            print('checked',lag,f)
