"""Independent mask enumeration, physical edges and preselected unilateral deviations."""
from audit_r2 import *
import itertools,sys
T=10_000_000
def offer(u,beta,legacy=False):
    f=u*(beta.shape[1]-1);i=f.astype(np.int32)
    z=np.take_along_axis(beta.T,i,axis=0);y=z+(f-i)*(np.take_along_axis(beta.T,i+1,axis=0)-z)
    if not legacy:y[z==0]=0
    return np.where(y>0,np.maximum(1,np.rint(y*T)),0).astype(np.int64)
def patterns(n):
    z=np.array([k for k in itertools.product((0,1),repeat=n) if not any(a*b for a,b in zip(k,k[1:]))],bool)
    return z,~(np.pad(z,((0,0),(1,0)))|np.pad(z,((0,0),(0,1))))
def test(n,r,a,size,seed):
    c=r['config'];g=c['g'];k=c['k'];v=a['vmax'];m=len(a['loc_row']);s=len(v)-m
    W=12 if m==864 else 8;N=m//W;h=N//(s+1);L=m//g**2
    assert not k or (c['blind'] and g==1)
    idx=np.arange(m).reshape(N//g,g,W//g,g).transpose(0,2,1,3).reshape(L,g*g)
    rank=np.random.default_rng(92631).permutation(8192)[:L+s]+1;base=rank.sum()+1
    assert base==r['priority_base']
    z,free=patterns(s)
    rng=np.random.default_rng(seed)
    # Choose one bidder and one fixed strategy per fit using only original held-out output.
    lo,hi=(0,m) if g==2 else (m,m+s)
    action,i=np.unravel_index(a['gains'][:,lo:hi].argmax(),(4,hi-lo));i+=lo
    name=a['deviations'][action];gain=[];samples=[]
    for start in range(0,size,1024):
        u=rng.random((1024,len(v)));vdraw=u*v
        b=offer(u,a['beta'],n.endswith('old'))
        if g==2:
            topid=idx[np.arange(L),b[:,idx].argmax(2)]
            high=np.take_along_axis(b,topid,1);values=np.take_along_axis(vdraw,topid,1)
        else:high=b[:,:m];values=vdraw[:,:m]
        raw=np.column_stack((high,b[:,m:]))*base-rank
        blocks=raw[:,:L].clip(0).reshape(len(b),s+1,-1).sum(2)
        scores=blocks@free.T+raw[:,L:]@z.T
        best=scores.argmax(1)
        reg=z[best];local=np.repeat(free[best],L//(s+1),axis=1)&(high>0)
        edges=np.zeros(len(u),int)
        if k or seed==[34,0]:
            # Label every occupied cell with its actual owner; zero denotes vacancy.
            ids=(local*np.arange(1,L+1)).reshape(len(u),N//g,W//g).repeat(g,1).repeat(g,2)
            for j in range(s):ids[reg[:,j],h*j:h*(j+2)]=m+j+1
            for x,y in [(ids[:,1:],ids[:,:-1]),(ids[:,:,1:],ids[:,:,:-1])]:
                edges+=((x!=y)&(x>0)&(y>0)).sum((1,2))
        w=((local*values).sum(1)+(reg*vdraw[:,m:]).sum(1)-edges*k/4)/m
        revenue=((local*high).sum(1)+(reg*b[:,m:]).sum(1))/T/m
        d=np.column_stack((w,revenue,edges,reg.sum(1)));samples.append(d)
        if seed==[34,0]:close(d,a['samples'][start:start+len(u)][:,[0,2,3,4]])
        alt=offer(u[:,i:i+1],a['strategy_'+name][i:i+1])[:,0]
        if name=='exit':alt=np.where(alt==0,0,b[:,i])
        if i<m:
            l=np.where(idx==i)[0][0];cell=i//(W*h);mask=free[:,cell]
            delta=scores[:,~mask].max(1)-scores[:,mask].max(1)+raw[:,l].clip(0)
            other=idx[l][idx[l]!=i]
            need=(b[:,other]+(other<i)).max(1)
            def wins(x):return (x>=need)&(x>0)&(x*base-rank[l]>delta)
            assert np.array_equal(wins(b[:,i]),local[:,l]&(topid[:,l]==i))
            cost=0
        else:
            j=i-m;mask=z[:,j]
            delta=scores[:,~mask].max(1)-scores[:,mask].max(1)+raw[:,L+j]
            def wins(x):return x*base-rank[L+j]>delta
            assert np.array_equal(wins(b[:,i]),reg[:,j])
            forced=np.flatnonzero(mask)[scores[:,mask].argmax(1)]
            cost=np.zeros(len(b))
            if k:
                for col in [j*h-1,(j+2)*h]:
                    if 0<=col<N:
                        occupied=np.where(free[forced,col//h],(b[:,col*W:(col+1)*W]>0).sum(1),W)
                        cost+=occupied*k/8
        def utility(x):return (vdraw[:,i]-x/T-cost)*wins(x)
        gain.append(2*(utility(alt)-utility(b[:,i]))/v[i])
    y=np.concatenate(gain);x=np.concatenate(samples)
    if seed==[34,0]:return
    return dict(job=n,bidder=i,action=name,original=a['gains'][action,i],gain=y.mean(),se=y.std(ddof=1)/size**.5,n=size,w=x[:,0].mean(),w_se=x[:,0].std(ddof=1)/size**.5),x[:,0]
if __name__=='__main__':
    mode=sys.argv[1];rows=[]
    for n,r,a in load('blind' if mode=='blind' else 'core'):
        if not (mode=='blind' or n.endswith(mode)):continue
        test(n,r,a,4096,[34,0])
        x,w=test(n,r,a,131072,[99171,16])
        np.save(H/(n+'.npy'),w)
        print(x,flush=True);rows.append(x);save('confirm_'+mode+'.csv',rows)
