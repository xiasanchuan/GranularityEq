"""Paired first-best crossings beyond the paper grid. No use of learned strategies."""
from pathlib import Path
import numpy as np
import csv, itertools
HERE=Path(__file__).resolve().parent

def solve(w,n,h,gs,alphas,seed,draws=65536):
    m=w*n
    r=n//h-1
    masks=np.array([z for z in itertools.product([0,1],repeat=r) if not any(a*b for a,b in zip(z,z[1:]))])
    free=1-np.pad(masks,((0,0),(1,0)))-np.pad(masks,((0,0),(0,1)))
    assert free.min()>=0
    # Regions span two stride blocks. In a free block, every licence is assigned
    # to its highest-value local. All those values share a positive multiplier.
    u=np.random.default_rng(seed)
    lr={g:[] for g in gs}
    rr=[]
    for _ in range(draws//1024):
        v=u.random((1024,n,w))
        vr=u.random((1024,r))*2*h*w
        rr.append(np.einsum('ij,kj->ik',vr,masks))
        for g in gs:
            best=v.reshape(-1,n//h,h//g,g,w//g,g).max(axis=(3,5)).sum(axis=(2,3))
            lr[g].append(np.einsum('ij,kj->ik',best,free))
    lr={g:np.concatenate(z) for g,z in lr.items()}
    rr=np.concatenate(rr)
    assert len(rr)==draws
    for a in alphas:
        regional=a*rr
        fb1=(regional+lr[1]).max(1)
        def gain(g,lam):
            return ((regional+(1+lam*(g*g-1))*lr[g]).max(1)-fb1)/m
        for g in gs[1:]:
            lo,hi=0.,1.
            assert gain(g,lo).mean()<0<gain(g,hi).mean()
            for _ in range(21):
                mid=(hi+lo)/2
                if gain(g,mid).mean()>0: hi=mid
                else: lo=mid
            t=(lo+hi)/2
            d=gain(g,t)
            diff=gain(g,.5)
            ix=(regional+(1+t*(g*g-1))*lr[g]).argmax(1)
            slope=(g*g-1)*lr[g][np.arange(draws),ix].mean()/m
            yield dict(W=w,alpha=a,g=g,profiles=draws,seed=seed,fb1=fb1.mean()/m,
                       gain_at_half=diff.mean(),gain_at_half_se=diff.std(ddof=1)/np.sqrt(draws),
                       lambda_cross=t,delta_method_se=d.std(ddof=1)/np.sqrt(draws)/slope)
if __name__=='__main__':
    rows=list(solve(8,32,4,[1,2,4],[1,.75,1.5],880127))+list(solve(12,72,12,[1,2,3,4,6,12],[1],120127))
    with (HERE/'first_best.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:print({k:round(v,7) for k,v in r.items()})
