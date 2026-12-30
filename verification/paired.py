"""No-interference W8, out-of-sample paired welfare and one-deviation tests."""
import numpy as np
import csv
from pathlib import Path
from replay import options, covered, M, W, N
HERE=Path(__file__).resolve().parent
D=HERE.parent/'results/eq_out/W8_lam'
profiles=[(1,0)]+[(g,x) for x in (.25,.275,.30,.35) for g in (2,4)]
def batches(g,lam,seed):
    path=D/(f'g{g}_k0_s0'+(f'_lam{lam:g}' if g>1 else '')+'.npz')
    with np.load(path) as a:
        beta,vm=a['beta'],a['vmax']
        assert np.array_equal(a['loc_col']*W+a['loc_row'],np.arange(M))
        assert np.all(beta[:,1:]>0)
    m=M//(g*g)
    idx=np.arange(M).reshape(N//g,g,W//g,g).transpose(0,2,1,3).reshape(m,g*g)
    free=~np.repeat(covered[:,::g],W//g,axis=1)
    rng=np.random.default_rng(seed)
    for _ in range(32):
        u=rng.random((2048,len(vm)))
        v=u*vm
        ix=np.arange(len(vm))
        x=u*(beta.shape[1]-1)
        j=x.astype(int)
        b=beta[ix,j]+(x-j)*(beta[ix,j+1]-beta[ix,j])
        bx=b[:,idx]
        best=bx.max(2)
        if g==1:rival=np.zeros_like(best)
        else:
            two=np.partition(bx,-2,axis=2)
            rival=np.where(bx==best[:,:,None],two[:,:,-2:-1],best[:,:,None]).reshape(len(u),M)[:,idx.ravel().argsort()]
        # Each column belongs to a stride block. Conditional assignment to a local
        # depends on which regional mask is best among those leaving it free.
        byblock=best.reshape(len(u),8,-1).sum(2)
        scores=np.einsum('ij,kj->ik',byblock,~covered[:,::4])+np.einsum('ij,kj->ik',b[:,M:],options)
        def difference(z):
            return np.stack([scores[:,~k].max(1)-scores[:,k].max(1) for k in z.T],axis=1)
        gap=difference(~covered[:,::4])
        crit_l=np.maximum(rival,(best+np.repeat(gap,m//8,axis=1)).repeat(g*g,axis=1)[:,idx.ravel().argsort()])
        crit=np.hstack([crit_l,b[:,M:]+difference(options.astype(bool))])
        w=b>crit
        z=scores.argmax(1)
        assert np.array_equal(w[:,M:],options[z].astype(bool))
        assert np.array_equal(w[:,idx].sum(2),free[z])
        yield u,v,b,w,crit,vm
def run(g,lam):
    bins=4000
    size=M+options.shape[1]
    weights=np.zeros((size,bins+1))
    for u,v,b,w,t,vm in batches(g,lam,5312):
        bins_i=np.clip((t/vm*bins).astype(int),0,bins)
        weights+=np.bincount((bins_i+np.arange(size)*(bins+1)).ravel(),minlength=weights.size).reshape(weights.shape)
    H=np.column_stack([np.zeros(size),weights[:,:-1].cumsum(1)])/65536
    x=np.linspace(0,1,129)
    grid=np.arange(bins+1)/bins
    br=np.stack([grid[np.argmax((x[:,None]-grid)*h,axis=1)] for h in H])
    result=[]
    dev=[]
    for u,v,b,w,t,vm in batches(g,lam,7543):
        # Linear interpolation of the trained deviation. Evaluate against exact
        # thresholds on new draws. Strict threshold ties checked below.
        f=u*128
        j=f.astype(int)
        ix=np.arange(size)
        alt=vm*(br[ix,j]+(f-j)*(br[ix,j+1]-br[ix,j]))
        assert not np.any((alt==t)&(alt>0))
        gain=((v-alt)*(alt>t)-(v-b)*w)*2/vm
        dev.append(gain.mean(0))
        result.append((v*w).sum(1)/M)
    y=np.array(result).ravel()
    a=np.array(dev)
    metrics=dict(g=g,lam=lam,welfare=y.mean())
    for lab,sl in [('local',slice(None,M)),('regional',slice(M,None))]:
        samp=a[:,sl]
        metrics[lab+'_mean']=samp.mean()
        metrics[lab+'_se']=samp.mean(1).std(ddof=1)/np.sqrt(len(a))
        metrics[lab+'_max']=samp.mean(0).max()
    return y,metrics
if __name__=='__main__':
    rows=[]
    for g,lam in profiles:
        y,r=run(g,lam)
        if g==1:base=y
        r.update(change=(y-base).mean(),paired_se=(y-base).std(ddof=1)/np.sqrt(len(y)))
        print(g,lam,*(round(z,7) for z in list(r.values())[2:]),flush=True)
        rows.append(r)
    with (HERE/'paired.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
