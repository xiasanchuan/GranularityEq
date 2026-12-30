"""Conditional thresholds from a forward/backward column DP for coarse, aware grids."""
from recover import *
import replay_new as rep
def dp(b,q):
    W,N,m,g=q['W'],q['N'],q['n_local'],q['g']
    H=W//g; n=N//g; L=q['ell']//g; h=g*q['kappa']/4; B=b.shape[1];ids=np.arange(B)
    assert q['local_local']==1 and q['wdp']=='aware' and H<=6
    starts=np.arange(len(b)-m)*(q['stride']//g)
    occ=np.array([[int(j>>i)&1 for i in range(H)] for j in range(1<<H)])
    k=len(occ);pc=occ.sum(1)
    # Choose at most one local per licence. Group in column-major order.
    group=np.arange(m).reshape(n,g,H,g).transpose(0,2,1,3).reshape(n*H,g*g)
    bids=b[group];best=bids.max(1);at=bids.argmax(1);win=group[np.arange(n*H)[:,None],at]
    bids[np.arange(n*H)[:,None],at,ids]=-np.inf
    runner=bids.max(1)
    node=occ.astype(float)@best.reshape(n,H,B)-h*(occ[:,1:]*occ[:,:-1]).sum(1)[:,None]
    def scan(nodes,st):
        prev=np.zeros((k,B));reg={};out=[];idx=[]
        begin=dict(zip(st,range(len(st))))
        for j,x in enumerate(nodes):
            # Predecessor is either a column of local licenses or a regional ending here.
            v=prev.copy();ix=np.broadcast_to(np.arange(k)[:,None],v.shape).copy()
            for bit in range(H):
                a=v.reshape(-1,2,1<<bit,B);z=ix.reshape(a.shape)
                d=a[:,1]-a[:,0];u=z[:,0].copy()
                z[:,0]=np.where(d>0,z[:,1],u)
                z[:,1]=np.where(d>h,z[:,1],u)
                a[:,0]+=np.maximum(d,0)
                a[:,1]-=np.minimum(d,h)
            if j in reg:
                r=reg[j]-h*pc[:,None];ix[r>v]=k-1
                np.maximum(v,r,out=v)
            if j in begin:reg[j+L]=v[-1]+b[m+begin[j]]
            out.append(v);idx.append(ix)
            prev=v+x
        return np.array(out),np.array(idx)
    A,I=scan(node,starts);D,J=scan(node[::-1],n-L-starts);D=D[::-1];J=J[::-1]
    local=A+node+D
    rs=A[starts,-1]+b[m:]+D[starts+L-1,-1]
    t=np.empty_like(b);c=np.zeros_like(b)
    for r,j in enumerate(starts):
        other=(starts<=j)&(j<starts+L)&(starts!=j)
        without=local[j].max(0)
        if other.any():without=np.maximum(without,rs[other].max(0))
        t[m+r]=without-rs[r]+b[m+r]
        c[m+r]=h*.5*(pc[I[j,-1]]+pc[J[j+L-1,-1]])
    for j in range(n):
        overlap=(starts<=j)&(j<starts+L)
        cover=rs[overlap].max(0) if overlap.any() else -np.inf
        for i in range(H):
            a=j*H+i;possible=np.where(occ[:,i])[0]
            z=possible[local[j,possible].argmax(0)]
            without=np.maximum(cover,local[j,occ[:,i]==0].max(0))
            base=without-local[j,z,ids]+best[a]
            t[group[a]]=np.maximum(best[a],base)
            t[win[a],ids]=np.maximum(runner[a],base)
            lateral=((I[j,z,ids]>>i)&1)+((J[j,z,ids]>>i)&1)
            c[group[a]]=h*.5*(lateral+occ[z,max(i-1,0):i].sum(1)+occ[z,i+1:i+2].sum(1))
    w=b>np.maximum(t,0)
    assert np.allclose(((b-c)*w).sum(0),np.maximum(local[0].max(0),rs[0]),rtol=1e-10,atol=1e-10)
    return np.maximum(t,0),c
if __name__=='__main__':
    rep.grid=dp;rows=[]
    for r in read('archive.csv'):
        src=r['source']
        if not src.startswith('W12/') or 'blind' in src or '_k0_' in src or float(r['worst_local'])<=.005:continue
        row,_=rep.run(src,32768);rows.append(row)
        save('positive.csv',rows);print(src,row['local_max'],flush=True)
