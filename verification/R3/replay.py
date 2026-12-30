"""NumPy-only W12 replay, using raw values and bid schedules rather than stored winners.
Use evaluation draws to fit a new tick-by-tick deviation and confirmation draws to test it.
"""
from audit import *
def offer(u,b,continuous=0):
    f=u*128;j=f.astype(np.int32)
    a=np.take_along_axis(b.T,j,axis=0)
    y=a+(f-j)*(np.take_along_axis(b.T,j+1,axis=0)-a)
    y[:,continuous:]*=a[:,continuous:]>0
    return np.where(y>0,np.maximum(1,np.rint(y*T)),0).astype(np.int64)
def hull(prices,cap):
    # Fitted profit is piecewise linear in value. For each attainable win count
    # only the smallest bid realizing that count can be optimal. Include exit.
    p=prices[prices<=cap].copy()
    p.sort()
    ix=np.r_[np.flatnonzero(p[1:]!=p[:-1])+1,len(p)] if len(p) else np.empty(0,dtype=int)
    bids=np.r_[0,p[ix-1]].astype(np.int64);num=np.r_[0,ix].astype(np.int64)
    while len(bids)>1:
        cross=np.diff(num*bids)/np.diff(num)
        bad=cross[:-1]>=cross[1:]
        if not bad.any():
            j=np.searchsorted(cross,cap,side='right')
            return cross[:j],bids[:j+1]
        keep=np.r_[True,~bad,True]
        bids=bids[keep];num=num[keep]
    return np.empty(0),bids
def test_hull():
    rng=np.random.default_rng(128)
    for _ in range(100):
        a=rng.integers(1,101,80);v=np.arange(0,80,.125)
        z,b=hull(a,80)
        y=b[np.searchsorted(z,v)]
        f=(v-y)*(a<=y[:,None]).sum(1)
        p=np.arange(81)
        eq(f,((v[:,None]-p)*(a<=p[:,None]).sum(1)).max(1))
def run(key,r,a,checkall=False):
    start=time.time();g=r['config']['g'];V=a['vmax'];L=M//g**2
    idx=np.arange(M).reshape(72//g,g,12//g,g).transpose(0,2,1,3).reshape(L,g*g)
    rank=np.random.default_rng(92631).permutation(8192)[:L+5]+1;base=rank.sum()+1
    assert base==r['priority_base']
    z=np.array([k for k in itertools.product((0,1),repeat=5) if not any(i*j for i,j in zip(k,k[1:]))],bool)
    free=~(np.pad(z,((0,0),(1,0)))|np.pad(z,((0,0),(0,1))))
    assert len(z)==13
    if checkall:
        total=np.zeros_like(a['gains']);ss=np.zeros_like(total)
        groups=np.zeros((2,len(total)))
    else:require=np.empty((N,869),np.uint32)
    devs=list(a['deviations']);deltas=[[],[]]
    maxerr=0;samplew=[];trial=[]
    stats=np.zeros((5,869));B=1024
    def pick(x,u,b,t,v):
        i=x['bidder'];act=x['action'];k='fine' if act=='exit' else act
        linear=int(k in ('pooled','linear75') and i<M)
        d=offer(u[:,i:i+1],a['strategy_'+k][i:i+1],linear)[:,0]
        if act=='exit':d=np.where(d==0,0,b[:,i])
        def profit(y):return (v[:,i]-y/T)*(y>=t[:,i])
        return 2*(profit(d)-profit(b[:,i]))/V[i]
    for phase in [0,1]:
        rng=np.random.default_rng([34 if not phase else 45,3])
        for startrow in range(0,N,B):
            sl=slice(startrow,startrow+B)
            u=rng.random((B,869));v=u*V
            b=offer(u,a['beta'],M if g==2 else 0)
            if g==1:high=b[:,:M];gross=v[:,:M]
            else:
                choices=b[:,idx]
                best=choices.argmax(2);lead=idx[np.arange(L),best]
                high=np.take_along_axis(b,lead,axis=1)
                gross=np.take_along_axis(v,lead,axis=1)
            ranks=np.column_stack((high,b[:,M:]))*base-rank
            local=ranks[:,:L].clip(0)
            score=local.reshape(B,6,-1).sum(2)@free.T+ranks[:,L:]@z.T
            win=score.argmax(1);regs=z[win]
            eligible=free[win].repeat(L//6,axis=1)
            chosen=eligible&(high>0)
            w=((chosen*gross).sum(1)+(regs*v[:,M:]).sum(1))/M
            def gap(opt):
                return np.column_stack([score[:,~col].max(1)-score[:,col].max(1) for col in opt.T])
            tl=((gap(free).repeat(L//6,axis=1)+local+rank[:L])//base+1).clip(1)
            t=np.empty_like(b)
            if g==2:
                # Rival ties in favour of lower bidder index.
                for j in range(4):
                    t[:,idx[:,j]]=np.maximum.reduce([tl]+[choices[:,:,i]+int(i<j) for i in range(4) if i!=j])
            else:t[:,:M]=tl
            t[:,M:]=((gap(z)+ranks[:,L:]+rank[L:])//base+1).clip(1)
            won=b>=t
            assert np.array_equal(won[:,M:],regs)
            if g==1:assert np.array_equal(chosen,won[:,:M])
            else:
                assert np.array_equal(chosen,won[:,idx].sum(2))
                assert np.array_equal(chosen,np.take_along_axis(won,lead,axis=1))
            y=(v-b/T)*won
            deltas[phase].append(np.column_stack([pick(r['confirmation'][lab],u,b,t,v) for lab in ('local','regional')]))
            if not phase:
                if checkall:
                    for j,act in enumerate(devs):
                        if act=='exit':
                            alt=np.where(fine==0,0,b)
                        else:
                            alt=offer(u,a['strategy_'+act],M if act in ('pooled','linear75') else 0)
                            if act=='fine':fine=alt
                        gain=2*((v-alt/T)*(alt>=t)-y)/V
                        total[j]+=gain.sum(0);ss[j]+=(gain**2).sum(0)
                        groups[0,j]+=(gain[:,:M].mean(1)**2).sum()
                        groups[1,j]+=(gain[:,M:].mean(1)**2).sum()
                    continue
                require[sl]=np.minimum(t,4000000000)
                ids=(chosen*np.arange(1,L+1)).reshape(B,72//g,12//g)
                for j in range(5):ids[regs[:,j],12*j//g:12*(j+2)//g]=L+j+1
                edges=np.zeros(B,int)
                for p,q in [(ids[:,1:],ids[:,:-1]),(ids[:,:,1:],ids[:,:,:-1])]:
                    edges+=g*((p>0)&(q>0)&(p!=q)).sum((1,2))
                # First best in real values, without quantization (value discrepancy checked).
                top=v[:,:M] if g==1 else v[:,idx].max(2)
                fb=(top.reshape(B,6,-1).sum(2)@free.T+v[:,M:]@z.T).max(1)/M
                rev=((chosen*high).sum(1)+(regs*b[:,M:]).sum(1))/T/M
                d=np.column_stack((w,fb,rev,edges,regs.sum(1)))
                err=np.abs(d-a['samples'][sl])
                assert err[:,[0,2,3,4]].max()<2e-11 and err[:,1].max()<2e-8,err.max(0)
                maxerr=max(maxerr,err.max())
                for j,val in enumerate([won,y,b/T,b/T*won,v*won]):stats[j]+=val.sum(0)
            else:
                eq(w,a['confirmation'][sl,0]);maxerr=max(maxerr,abs(w-a['confirmation'][sl,0]).max())
                alt=np.empty_like(b)
                for j,(brk,bids) in enumerate(lines):
                    alt[:,j]=bids[np.searchsorted(brk,v[:,j]*T)]
                assert (alt/T-v).max()<1e-10
                gain=2*((v-alt/T)*(alt>=t)-y)/V
                trial.append(np.stack((gain.sum(0),(gain**2).sum(0))))
        if checkall:
            avg=total/N;se=np.sqrt(np.maximum(0,ss/N-avg**2)/(N-1))
            eq(avg,a['gains']);eq(se,a['gain_se'])
            for j,(label,sub) in enumerate([('local',slice(0,M)),('regional',slice(M,None))]):
                group_se=np.sqrt(np.maximum(0,groups[j]/N-avg[:,sub].mean(1)**2)/(N-1))
                eq(group_se,[r['deviations'][label][act]['se'] for act in devs])
            rec=dict(job=key,estimates=avg.size,err=np.abs(avg-a['gains']).max(),se_err=np.abs(se-a['gain_se']).max())
            save('all_'+key+'.csv',[rec]);print(rec,flush=True);return
        deltas[phase]=np.concatenate(deltas[phase])
        if not phase:
            for j,nm in enumerate(['win_eq','U_mc','mean_bid','paid']):eq(stats[j]/N,a[nm])
            for j,lab in enumerate(['local','regional']):
                conf=r['confirmation'][lab];col=conf['bidder'];act=devs.index(conf['action'])
                eq(deltas[phase][:,j].mean(),a['gains'][act,col])
                eq(deltas[phase][:,j].std(ddof=1)/np.sqrt(N),a['gain_se'][act,col])
            print(key,'verified evaluation',round(time.time()-start),flush=True)
            lines=[hull(require[:,i],round(V[i]*T)) for i in range(869)]
            del require
            print(key,'fit',round(time.time()-start),flush=True)
        else:eq(deltas[phase],a['confirmation'][:,1:])
    sm,sq=np.sum(trial,0);mean=sm/N;se=np.sqrt(np.maximum(sq/N-mean**2,0)/(N-1))
    rec=dict(job=key,max_error=maxerr,rows=2*N)
    for label,lo,hi in [('local',0,M),('regional',M,869)]:
        i=lo+mean[lo:hi].argmax()
        rec.update({label+'_bidder':i,label+'_max':mean[i],label+'_se':se[i],label+'_avg':mean[lo:hi].mean(),label+'_over':int((mean[lo:hi]>.005).sum())})
    save('tick_'+key+'.csv',[dict(bidder=i,gain=y,se=se[i],actions=len(lines[i][1])) for i,y in enumerate(mean)])
    save('replay_'+key+'.csv',[rec])
    print(key,round(time.time()-start),mean[:M].max(),mean[M:].max(),flush=True)
if __name__=='__main__':
    test_hull()
    for i,(n,r,a) in enumerate(records(archive())):
        if i%int(sys.argv[2])==int(sys.argv[1]):run(n,r,a,"--gains" in sys.argv)
