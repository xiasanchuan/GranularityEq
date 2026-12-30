"""Independent paired deviation screen. No original GPU code or pickle required."""
from recover import *
import itertools,sys,time
def chain(b,q):
    n=len(b)-1; c=q['kappa']/8; h=2*c if q['wdp']=='aware' else 0.
    def sweep(seq):
        a=np.zeros_like(b); e=np.zeros_like(b); M=np.zeros_like(b)
        for i,x in enumerate(seq):
            d=x-a[i]
            a[i+1]=d.clip(0,h)
            e[i+1]=(d>h)*c
            M[i+1]=M[i]+np.maximum(d,0)
        return a[:-1],e[:-1],M
    l,u,A=sweep(b[:-1]); r,v,B=sweep(b[-2::-1])
    t=np.empty_like(b); cost=np.zeros_like(b)
    t[:-1]=l+r[::-1]+np.maximum(b[-1]-(A[:-1]+B[-2::-1]),0)
    t[-1]=A[-1];cost[:-1]=u+v[::-1]
    return t,cost
def grid(b,q):
    W,N,m,g=q['W'],q['N'],q['n_local'],q['g']; s=len(b)-m
    assert q['wdp']=='blind' or q['kappa']==0
    h=q['stride'];nb=N//h
    assert q['ell']==2*h and h%g==0
    z=np.array([k for k in itertools.product((0,1),repeat=s) if not any(a*d for a,d in zip(k,k[1:]))],bool)
    free=~(np.pad(z,((0,0),(1,0))) | np.pad(z,((0,0),(0,1))))
    i=np.arange(m).reshape(N//g,g,W//g,g).transpose(0,2,1,3).reshape(-1,g*g)
    by=b[i];top=by.max(1);at=by.argmax(1)
    rival=np.zeros_like(top)
    if g>1:
        by[np.arange(len(i))[:,None],at,np.arange(b.shape[1])]=-1
        rival=by.max(1)
    scores=free.astype(float)@top.reshape(nb,-1,b.shape[1]).sum(1)+z.astype(float)@b[m:]
    def gap(x):return np.stack([scores[~k].max(0)-scores[k].max(0) for k in x.T])
    t=np.empty_like(b);t[m:]=np.maximum(0,b[m:]+gap(z))
    base=top+np.repeat(gap(free),len(i)//nb,axis=0)
    t[i]=np.maximum(top,base)[:,None,:]
    t[i[np.arange(len(i))[:,None],at],np.arange(b.shape[1])]=np.maximum(base,rival)
    r=np.arange(m)%W//g;y=np.arange(m)//W//g;j=np.arange(s)*h
    degree=np.r_[g*((r>0)*1+(r<W//g-1)+(y>0)+(y<N//g-1)),W*((j>0)*1+(j+2*h<N))]
    w=b>t;mask=scores.argmax(0)
    assert np.array_equal(w[m:],z[mask].T)
    assert np.array_equal(w[i].sum(1),np.repeat(free[mask].T,len(i)//nb,axis=0))
    return t,degree[:,None]*(q['kappa']/8)
def draws(q,beta,vm,seed,num):
    rng=np.random.default_rng(seed)
    for _ in range(num//2048):
        u=rng.random((2048,len(vm))).T.copy()
        b=np.stack([np.interp(x,np.linspace(0,1,len(y)),y) for x,y in zip(u,beta)])
        t,c=(chain if q['W']==1 else grid)(b,q)
        yield u,b,t,c
def fit(q,beta,vm,num):
    A=2000;V=256
    actions=np.unique(np.r_[np.arange(A+1)/A,10.**np.arange(-13,-3), .25*q['kappa']*np.arange(1,3)+1e-12])
    actions=actions[actions<=1]
    n=len(vm);H=np.zeros((n,len(actions)+1));J=np.zeros_like(H)
    for u,b,t,c in draws(q,beta,vm,931700,num):
        # First bid STRICTLY exceeding each conditional price. Zero always withdraws.
        ix=np.searchsorted(actions,t/vm[:,None],side='right')
        for i in range(n):
            H[i]+=np.bincount(ix[i],minlength=H.shape[1])
            if c.shape[1]!=1:J[i]+=np.bincount(ix[i],weights=c[i],minlength=H.shape[1])/vm[i]
    if c.shape[1]==1:J=H*(c/vm[:,None])
    def choose(h,j):
        valid=np.flatnonzero(h[:-1]); valid=np.r_[0,valid]
        a=actions[valid];P=h[:-1].cumsum()[valid];C=j[:-1].cumsum()[valid]
        vals=(np.arange(V)+.5)/V
        return a[np.argmax(vals[:,None]*P-(a*P+C),axis=1)]
    return np.stack([choose(h,j) for h,j in zip(H,J)])
def run(src,num):
    q=json.loads((R/src).read_text());m=q['n_local']
    with np.load((D/src).with_suffix('.npz')) as f:beta=f['beta'];vm=f['vmax']
    br=fit(q,beta,vm,num);vmax=vm[:,None];cells=q['W']*q['N']
    agg=[]; exitg=[];W=[];C=[];B=[]
    for u,b,t,c in draws(q,beta,vm,781040,num):
        v=u*vmax;alt=np.minimum(v,vmax*br[np.arange(len(vm))[:,None],(u*br.shape[1]).astype(int)])
        w=b>t
        y=(v-b-c)*w
        agg.append((2*((v-alt-c)*(alt>t)-y)/vmax).mean(1))
        exitg.append((-2*y*(v<c)/vmax)[:m].mean() if q['wdp']=='blind' else 0.)
        W.append(((v-c)*w).sum(0)/cells);C.append((c*w).sum()/cells/b.shape[1]);B.append((b[:m]/vmax[:m]).mean()*2)
    W=np.concatenate(W);a=np.stack(agg)
    row=dict(source=src,n_per_split=num,old_W=q['welfare_eq_per_cell'],W=W.mean(),W_se=W.std(ddof=1)/np.sqrt(num),cost=np.mean(C),bid_ratio=np.mean(B),exit_gain=np.mean(exitg),exit_se=np.std(exitg,ddof=1)/np.sqrt(len(a)))
    for key,sl in [('local',slice(m)),('regional',slice(m,None))]:
        b=a[:,sl];i=b.mean(0).argmax()
        for label,x in [('mean',b.mean(1)),('max',b[:,i])]:
            row[key+'_'+label]=x.mean();row[key+'_'+label+'_se']=x.std(ddof=1)/np.sqrt(len(x))
        row[key+'_index']=int(i)
    return row,W
if __name__=='__main__':
    mode=sys.argv[1];num=int(sys.argv[2]);rows=[];t=time.time()
    for r in read('archive.csv'):
        src=r['source']
        if mode=='chain' and not src.startswith('CHAIN'):continue
        if mode=='blind' and not ('W12' in src and 'blind' in src):continue
        if mode=='zero' and not src.startswith(('W12/g1_k0_','W12/g2_k0_','W12/g3_k0_','W12/g4_k0_','W12/g6_k0_','W12/g12_k0_')):continue
        q=json.loads((R/src).read_text())
        if mode=='zero' and q['g']!=1 and q['lam'] not in [.25,.3,.5]:continue
        row,w=run(src,num)
        if mode=='zero':np.save(HERE/(Path(src).stem+'.npy'),w)
        rows.append(row)
        save(mode+'.csv',rows)
        if len(rows)%10==0 or mode!='chain':print(len(rows),src,round(time.time()-t,2),flush=True)
