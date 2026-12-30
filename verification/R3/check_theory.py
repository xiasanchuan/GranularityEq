"""Independent, deterministic small-instance tests of the identities in Sections III and IV."""
from audit import *
def arrangements(n):
    z=np.array(list(itertools.product([0,1],repeat=n)),int)
    edges=(z[:,:-1]*z[:,1:]).sum(1)
    return z,edges
def path(n):
    b=np.array(list(itertools.product(range(4),repeat=n)),int)
    z,e=arrangements(n)
    admissible=((b==0).astype(int)@z.T==0)
    raw=b@z.T
    out=[]
    for price in (0,1,2,3,4):
        # Units are a third of the maximum bid. price=2c. Maximize score,
        # then minimize adjacent pairs, then choose the lowest mask index.
        score=raw-price*e
        feasible=np.where(admissible,score,-1000)
        winner=(feasible*(n+1)-e).argmax(1)
        val=feasible.max(1)
        assert np.all(score.max(1)==val)
        if price>=3: assert np.all(e[winner]==0)
        if price==0: assert np.array_equal(z[winner],b>0)
        def step(B):
            delta=np.full((len(B),n+1),-10)
            value=np.zeros_like(delta)
            for j in range(n):
                delta[:,j+1]=B[:,j]-np.clip(delta[:,j],0,price)
                value[:,j+1]=value[:,j]+np.maximum(0,delta[:,j+1])
            return delta,value
        dl,vl=step(b);dr,vr=step(b[:,::-1])
        assert np.array_equal(vl[:,-1],val)
        if price>=3:
            a=0
            for j in range(n):
                a=np.maximum(b[:,j]-a,0)
                assert np.array_equal(a,np.maximum(dl[:,j+1],0))
        tested=ties=endpoint=0
        for i in range(n):
            left,right=dl[:,i],dr[:,n-1-i]
            charge=np.clip(left,0,price)+np.clip(right,0,price)
            without=vl[:,i]+vr[:,n-1-i]
            excl=feasible[:,z[:,i]==0].max(1)
            assert np.array_equal(excl,without)
            # Including i hypothetically is permitted even if its current bid is zero.
            with_i=np.where(z[:,i]==1,score,-1000).max(1)
            assert np.array_equal(with_i,without+b[:,i]-charge)
            for B in sorted({0,1,2,3,4,3*n}):
                threshold=charge+np.maximum(0,B-without)
                won=(val>=B)&(z[winner,i]==1)
                assert (won[b[:,i]>threshold]).all()
                assert not won[b[:,i]<threshold].any()
                assert not won[b[:,i]==0].any()
                if i>0:
                    use=won&(left!=price)
                    assert np.array_equal(z[winner[use],i-1],left[use]>price)
                if i<n-1:
                    use=won&(right!=price)
                    assert np.array_equal(z[winner[use],i+1],right[use]>price)
                tested+=len(b)
                endpoint+=len(b)*int(i in [0,n-1])
                ties+=int((b[:,i]==threshold).sum())
        out.append(dict(n=n,pair_cost=price,cases=tested,ties=ties,endpoint=endpoint))
    return out
def test_extras():
    # A reset must erase every starting condition.
    for c in range(1,6):
        for i,j,k in itertools.product(range(6),repeat=3):
            if i<j and k<=min(j-i,c):
                a=np.arange(c+1)
                for u in (i,j,k):a=np.clip(u-a,0,c)
                assert np.all(a==0)
    # Analytic local best responses for outside CDF H(b)=b^a, b in (0,1].
    for m in (2,3,4,16):
        for a in (0,.5,1,2,5):
            slope=(m-1+a)/(m+a)
            assert slope>=(m-1)/m
            x=np.linspace(.001,1,301)
            b=np.linspace(0,1,4001)
            win=b**a*np.minimum(b/slope,1)**(m-1)
            candidate=(1-slope)*x*(slope*x)**a*x**(m-1)
            assert np.max(((x[:,None]-b)*win).max(1)-candidate)<1e-12
    # Count shared edges directly on W8 and W12 for every compatible subset.
    for W,N,l,num in [(8,32,8,34),(12,72,24,13)]:
        z,e=arrangements(2*N//l-1)
        assert sum(e==0)==num
        for r in z[e==0]:
            owner=np.arange(W*N).reshape(W,N)
            for j in np.flatnonzero(r):
                owner[:,j*l//2:j*l//2+l]=-1-j
            borders=sum((np.diff(owner,axis=i)!=0).sum() for i in (0,1))
            assert borders==2*W*N-W-N-sum(r)*(2*W*l-W-l)
    assert round((2*864-12-72-2.465*(576-12-24))/(4*864),5)==.09054
    assert abs(((.75-.125)*(1+2*.125)-.75)-1/32)<1e-15
if __name__=='__main__':
    test_extras()
    rows=[r for n in range(1,7) for r in path(n)]
    save('theory_cases.csv',rows)
    print('passed', {k:sum(r[k] for r in rows) for k in ['cases','ties','endpoint']})
