"""Sensitivity: bid 3v/4 on each four-cell licence. Keep the fitted regional schedules.
This diagnostic profile is specified directly and is not a new equilibrium fit.
"""
from confirm import *
def trials(a,seed,size):
    vm=a['vmax'];z,free=patterns(5);rng=np.random.default_rng(seed)
    idx=np.arange(864).reshape(36,2,6,2).transpose(0,2,1,3).reshape(216,4)
    rank=np.random.default_rng(92631).permutation(8192)[:221]+1;base=rank.sum()+1
    for _ in range(size//1024):
        u=rng.random((1024,869))
        b=np.rint(.75*vm[0]*u[:,idx]*T).astype(np.int64)
        reg=offer(u[:,864:],a['beta'][864:])
        high=b.max(2);lead=b.argmax(2)
        packed=np.column_stack((high,reg))*base-rank
        scores=packed[:,:216].clip(0).reshape(1024,6,-1).sum(2)@free.T+packed[:,216:]@z.T
        def gap(k):
            return np.column_stack([scores[:,~j].max(1)-scores[:,j].max(1) for j in k.T])
        need=((gap(free).repeat(36,axis=1)+packed[:,:216].clip(0)+rank[:216])//base+1).clip(1)
        other=np.empty_like(b)
        for j in range(4):other[:,:,j]=np.maximum.reduce([b[:,:,i]+int(i<j) for i in range(4) if i!=j])
        tl=np.maximum(need[:,:,None],other)
        tr=((gap(z)+packed[:,216:]+rank[216:])//base+1).clip(1)
        t=np.empty_like(u,dtype=np.int64);t[:,idx]=tl;t[:,864:]=tr
        bids=np.empty_like(t);bids[:,idx]=b;bids[:,864:]=reg
        win=bids>=t;best=scores.argmax(1)
        assert np.array_equal(win[:,864:],z[best])
        assert np.array_equal(win[:,idx].sum(2),free[best].repeat(36,axis=1)&(high>0))
        yield u,bids,t,win
def run(n,r,a):
    vm=a['vmax'];K=4000
    hist=np.zeros((869,K+1))
    for u,b,t,w in trials(a,[99171,15],65536):
        # First bid that reaches the integer threshold on the evenly spaced grid.
        j=((t*K+np.rint(vm*T).astype(np.int64)-1)//np.rint(vm*T).astype(np.int64)).clip(0,K+1)
        for i in range(869):hist[i]+=np.bincount(j[:,i],minlength=K+2)[:-1]
    def opt(h):
        q=np.r_[0,np.flatnonzero(h)]
        x=q/K;p=h.cumsum()[q]
        return x[np.argmax((np.arange(129)[:,None]/128-x)*p,axis=1)]
    a1=np.stack([opt(h) for h in hist])*vm[:,None]
    # Pooled local thresholds within each common regional footprint.
    a2=a1.copy()
    for j in range(6):
        sl=slice(j*144,(j+1)*144)
        a2[sl]=opt(hist[sl].sum(0))*vm[0]
    welfare=[];allgain=[]
    for u,b,t,w in trials(a,[99171,16],131072):
        v=u*vm;y=(v-b/T)*w
        welfare.append((v*w).sum(1)/864)
        ga=[]
        for strategy in [a1,a2]:
            alt=offer(u,strategy,True)
            ga.append((2*((v-alt/T)*(alt>=t)-y)/vm).mean(0))
        allgain.append(ga)
    w=np.concatenate(welfare);g=np.array(allgain)
    x=w-np.load(H/'W12_g1_lam0_refit.npy')
    row=dict(job=n,welfare=w.mean(),change=x.mean(),paired_se=x.std(ddof=1)/np.sqrt(len(x)))
    for label,s in [('local',slice(864)),('regional',slice(864,None))]:
        a=g[:,:,s];j,i=np.unravel_index(a.mean(0).argmax(),a.shape[1:])
        row[label+'_max']=a[:,j,i].mean();row[label+'_max_se']=a[:,j,i].std(ddof=1)/np.sqrt(len(a))
        row[label+'_mean']=a.mean((0,2)).max()
    np.savez_compressed(H/(n+'_smooth.npz'),w=w,individual=a1,pooled=a2,batch_gains=g)
    return row
if __name__=='__main__':
    for n,r,a in load('core'):
        if n=='W12_g2_lam'+sys.argv[1]+'_refit':
            x=run(n,r,a);save('smooth'+sys.argv[1]+'.csv',[x]);print(x)
