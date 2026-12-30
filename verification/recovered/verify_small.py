"""Compare all conditional prices and incident costs to direct allocation enumeration."""
from positive import dp
from replay_new import chain,grid
import numpy as np,itertools
def test(W,N,g,L,s,k,blind,fn,sparse=False):
    m=W*N;starts=list(range(0,N-L+1,s));S=m+len(starts)
    q=dict(W=W,N=N,g=g,n_local=m,ell=L,stride=s,kappa=k,wdp='blind' if blind else 'aware',local_local=1)
    cells=[]
    for i in range(m):
        cells.append({j for j in range(m) if (j%W//g,j//W//g)==(i%W//g,i//W//g)})
    cells+=[set(range(j*W,(j+L)*W)) for j in starts]
    edge=np.zeros((S,S))
    for i,a in enumerate(cells):
        for j,b in enumerate(cells):
            if not a&b:edge[i,j]=sum(abs(x%W-y%W)+abs(x//W-y//W)==1 for x in a for y in b)*k/8
    masks=[]
    def visit(i,taken,mask):
        if i==S:masks.append(mask);return
        visit(i+1,taken,mask+[0])
        if not taken&cells[i]:visit(i+1,taken|cells[i],mask+[1])
    visit(0,set(),[])
    x=np.array(masks);e=x@edge
    bids=np.random.default_rng(700+N).uniform(1e-5,1,(S,64));bids[m:]*=W*L
    vacant=list(range(0,m,2)) if sparse else []
    if sparse:
        vacant=sorted(set(vacant+list(range(g*W))))
        bids[vacant]=0.
        x=x[x[:,vacant].sum(1)==0];e=x@edge
    T,C=fn(bids,q);C=np.broadcast_to(C,T.shape)
    score=x@bids-(0 if blind else (x*e).sum(1)[:,None])
    for i in range(S):
        if i in vacant:continue
        j=np.flatnonzero(x[:,i]);who=j[score[j].argmax(0)]
        t=score[x[:,i]==0].max(0)-score[who,np.arange(64)]+bids[i]
        assert np.allclose(t,T[i],rtol=0,atol=1e-12)
        assert np.allclose(e[who,i],C[i],rtol=0,atol=1e-12)
    return (S-len(vacant))*64
total=0
for k in [0,.25,.5,1,2,4,8]:
    for blind in [False,True]:
        total+=test(1,7,1,7,7,k,blind,chain)
        if blind or not k:
            total+=test(2,6,1,2,1,k,blind,grid)
            total+=test(2,8,2,4,2,k,blind,grid)
    total+=test(2,5,1,2,1,k,False,dp)
    total+=test(2,8,2,4,2,k,False,dp)
    total+=test(3,4,1,2,1,k,False,dp)
    total+=test(2,8,2,4,2,k,False,dp,True)
    total+=test(3,4,1,2,1,k,False,dp,True)
print('Passed conditional price and cost checks:',total)
