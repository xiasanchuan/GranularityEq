"""Continuous bid schedules, saved knot diagnostics, and fresh opportunity thresholds.
Run in the review tree with Python 3 and NumPy. No training or CUDA is used.
"""
from audit import *
old_file=ROOT/'data/Granularity_R2_results/Granularity_R2_core_main.tar.gz'
idx=np.arange(864).reshape(36,2,6,2).transpose(0,2,1,3).reshape(216,4)
def old():
    with tarfile.open(old_file,'r:gz') as z:
        for x in z:
            if x.name.endswith('/strategies.npz') and '/W12_g2_' in x.name:
                key=x.name.split('/')[-2]
                row=next(q for q in read('../R2/jobs.csv') if q['job']==key)
                blob=z.extractfile(x).read()
                assert sha(blob)==row['sha256']
                with np.load(io.BytesIO(blob),allow_pickle=False) as db:
                    yield key,row,dict(db)
def knots(key,r,a,series):
    b=a['beta'][:M];s=float(a['vmax'][0]);x=np.linspace(0,1,b.shape[1])
    assert np.all(a['loc_col']*12+a['loc_row']==np.arange(M))
    assert np.all(a['vmax'][:M]==s) and np.all(b[:,0]==0)
    ratio=b[:,1:]/(s*x[1:])
    diff=b[:,1:]-s*x[1:]*.75
    sampled=2*a['mean_bid'][:M].mean()/s
    eq(sampled,float(r['bid_over_value_local']))
    # Uniform types, piecewise linear strategy. A zero left endpoint means exit
    # until the next knot in R2 refits, but not in the old or R3 local schedules.
    inc=np.diff(b,axis=1)
    linear=(series!='R2_refit')
    areas=(b[:,:-1]+b[:,1:])*(1. if linear else (b[:,:-1]>0))
    ir=areas.mean(axis=1)/s
    asym=np.ptp(b[idx],axis=1).max(1)
    out=dict(series=series,job=key,scale=s,knots=b.shape[1],positive_type_knots=diff.size,
             same_schedules=int((asym<1e-12).sum()),max_sibling_gap=float(asym.max()),
             strictly_increasing=int((inc>1e-12).all(1).sum()),min_step=float(inc.min()),
             bidders_below=int((diff < -1e-12).any(1).sum()),knots_below=int((diff < -1e-12).sum()),
             min_ratio=float(ratio.min()),max_ratio=float(ratio.max()),min_excess=float(diff.min()),
             sampled_ratio=sampled,continuous_ratio=ir.mean(),bidders_mean_below=int((ir<.75-1e-12).sum()))
    if series=='R3':
        assert out['same_schedules']==216 and out['strictly_increasing']==864 and not out['knots_below']
        assert np.all(b==b[::144].repeat(144,axis=0))
    print('knots',key,*[out[f] for f in ['same_schedules','strictly_increasing','bidders_below','knots_below','min_ratio','continuous_ratio']],flush=True)
    return out
def opportunities(key,a,n=65536):
    # The highest local bid on each of 216 licences has type CDF x^4.
    # Independently resample that type and the five regional types. Use
    # continuous bids BEFORE tick rounding and exact integration in type.
    rng=np.random.default_rng([74219,2]); b=a['beta'];s=a['vmax'][0];x=np.linspace(0,1,129)
    Z=np.array([z for z in itertools.product([0,1],repeat=5) if not any(u*v for u,v in zip(z,z[1:]))])
    assert len(Z)==13
    free=1-np.pad(Z,((0,0),(0,1)))-np.pad(Z,((0,0),(1,0)))
    k=2048
    count=np.zeros((6,129));mom=count.copy();wins=np.zeros(6)
    for start in range(0,n,k):
        top=rng.random((k,6,36))**.25
        bids=np.stack([np.interp(top[:,j],x,b[144*j]) for j in range(6)],1)
        u=rng.random((k,5));reg=np.zeros_like(u)
        for j in range(5):
            br=b[864+j]
            reg[:,j]=np.where(br[(128*u[:,j]).astype(int)]>0,np.interp(u[:,j],x,br),0)
        totals=bids.sum(2)@free.T+reg@Z.T
        for j in range(6):
            # Difference between best score covering j and best leaving j free
            # with the focal licence removed, independent of its four types.
            outside=totals[:,free[:,j]==0].max(1)
            avail=totals[:,free[:,j]==1].max(1)
            threshold=bids[:,j,:]+(outside-avail)[:,None]
            assert np.all((bids[:,j,:]>threshold)==(free[totals.argmax(1),j:j+1]>0))
            wins[j]+=np.sum(outside<avail)
            beta=b[144*j]; p=threshold.ravel()
            loc=np.searchsorted(beta,p,side='right')
            # For cut t0=beta^{-1}(p), integral t^3 1{beta(t)>p} dt
            # on [0,x] equals (x^4-t0^4)_+ / 4.
            t0=np.interp(p,beta,x)
            count[j]+=np.bincount(loc,minlength=130)[:129]
            mom[j]+=np.bincount(loc,weights=t0**4,minlength=130)[:129]
    rows=[]
    for j in range(6):
        c=count[j].cumsum()[1:]; h=c/(n*36);t=x[1:]; Q=t**3*h
        assert np.all(h>0)
        integ=(t**4*c-mom[j].cumsum()[1:])/(4*36*n)
        target=s*(t-integ/Q)
        assert np.min(target/(s*t))>=.75-1e-11
        beta=b[j*144,1:];delta=(target-beta)/s
        # For H corresponding to this schedule, U(x)-s int Q=(target-beta)Q.
        rows.append(dict(job=key,strip=j+1,draws=n,min_H=h.min(),max_H=h.max(),
            area= wins[j]/n,min_implied_ratio=min(target/(s*t)),max_implied_ratio=max(target/(s*t)),
            max_abs_schedule_gap_over_scale=abs(delta).max(),max_abs_utility_gap_over_mean=2*abs(delta*Q).max()))
    print('fresh',key,max(r['max_abs_schedule_gap_over_scale'] for r in rows),flush=True)
    return rows
if __name__=='__main__':
    data=[knots(k,r,a,'R2_refit' if k.endswith('refit') else 'R2_original') for k,r,a in old()]
    assert len(data)==6
    checks=[]
    for k,r,a in records(archive()):
        if r['config']['g']==2:
            data.append(knots(k,r,a,'R3'))
            checks.extend(opportunities(k,a))
    assert len(data)==12 and len(checks)==36
    save('bid_bound.csv',data)
    save('envelope_check.csv',checks)
