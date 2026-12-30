"""Independent welfare check for the eight W12 runs using strip-level dynamic programming."""
import io, tarfile
import numpy as np
from pathlib import Path
fpath=Path(__file__).resolve().parents[2]/'data/Granularity_R3_results/Granularity_R3_all.tar.gz'
def solve(u,values,beta,g,rank):
    n=len(u)
    q=u*128
    left=q.astype(np.int32)
    idx=np.arange(869)
    low=beta[idx,left]
    high=beta[idx,left+1]
    x=low+(high-low)*(q-left)
    if g==2:
        x[:,864:]*=low[:,864:]>0
    else:x*=low>0
    b=np.where(x>0,np.maximum(1,np.rint(x*1e7)),0).astype(np.int64)
    v=u*values
    count=864//g**2
    ids=np.arange(864).reshape(72//g,g,12//g,g).transpose(0,2,1,3).reshape(count,-1)
    selected=ids[np.arange(count),b[:,ids].argmax(2)]
    vi=v[np.arange(n)[:,None],selected]
    bi=b[np.arange(n)[:,None],selected]
    # A regional bid spans exactly two consecutive strips. Solve by suffix length.
    score=np.hstack((bi,b[:,864:]))*(1+sum(rank))-rank
    sl=score[:,:count].clip(0).reshape(n,6,-1).sum(-1)
    vl=(vi*(bi>0)).reshape(n,6,-1).sum(-1)
    fl=v[:,ids].max(-1).reshape(n,6,-1).sum(-1)
    def best(score_s,score_r,util_s,util_r):
        a,y=np.zeros(n,dtype=score_s.dtype),np.zeros(n)
        c,d=score_s[:,0],util_s[:,0]
        for j in range(1,6):
            use=c+score_s[:,j]>a+score_r[:,j-1]
            a,c=c,np.where(use,c+score_s[:,j],a+score_r[:,j-1])
            y,d=d,np.where(use,d+util_s[:,j],y+util_r[:,j-1])
        return d/864
    return best(sl,score[:,count:],vl,v[:,864:]),best(fl,v[:,864:],fl,v[:,864:])
if __name__=='__main__':
    checked = 0
    with tarfile.open(fpath,'r:gz') as ar:
        for it in ar:
            if not it.name.endswith('strategies.npz'):continue
            with np.load(io.BytesIO(ar.extractfile(it).read()),allow_pickle=False) as s:
                g=1 if 'g1_' in it.name else 2
                rank=np.random.default_rng(92631).permutation(8192)[:864//g**2+5]+1
                val,bid=s['vmax'],s['beta']
                err=[]
                for seed,data in [(34,'samples'),(45,'confirmation')]:
                    rng=np.random.default_rng([seed,3]); stored=s[data]
                    w=np.vstack([np.stack(solve(rng.random((512,869)),val,bid,g,rank),1) for _ in range(256)])
                    err.append(abs(w[:,0]-stored[:,0]).max())
                    if seed==34:err.append(abs(w[:,1]-stored[:,1]).max())
                print(it.name,err,flush=True)
                assert max(err)<2e-8
                checked += 1
    assert checked == 8
