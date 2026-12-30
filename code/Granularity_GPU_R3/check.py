"""Independent geometry-based enumeration, threshold/tie and historical regression tests."""
import argparse,sys
from pathlib import Path
import numpy as np
import torch
from solver import Solver,TICK,make_economy,economy
from experiment import Hist,move,offers,ticks,batches

def masks(e,g):
    W,N=e['W'],e['N']
    n=e['n_bidders']
    mask=np.zeros((n,W,N),bool)
    m=e['n_local']
    for i,(a,b) in enumerate(zip(e['loc_row'],e['loc_col'])):
        mask[i,a//g*g:a//g*g+g,b//g*g:b//g*g+g]=True
    for j,a in enumerate(e['reg_start']):mask[m+j,:,a:a+e['ell']]=True
    return mask

def reference(s,e,b):
    # Deliberately built from cells, not the model's pair tables.
    n=e['n_bidders']
    X=((np.arange(1<<n)[:,None]>>np.arange(n))&1)
    A=masks(e,s.md.g)
    X=X[(X@A.reshape(n,-1).astype(int)<=1).all(1)]
    adj=np.zeros((n,n),int)
    for i in range(n):
        for j in range(i):
            if not s.md.local_local and i<e['n_local']:continue
            a,d=A[i],A[j]
            adj[i,j]=adj[j,i]=int((a[1:]&d[:-1]).sum()+(a[:-1]&d[1:]).sum()
                             +(a[:,1:]&d[:,:-1]).sum()+(a[:,:-1]&d[:,1:]).sum())
    touch=X@adj
    edges=(touch*X).sum(1)//2
    rank=s.rank.cpu().numpy()
    penalty=np.r_[rank[:s.L][s.md.loc_var],rank[s.L:]]
    ans=[]
    for row in b:
        score=(X@row-s.cost*edges)*s.base-X@penalty
        # Tied local bidders on one licence go to the lowest bidder ID.
        tie=X@(1<<np.arange(n-1,-1,-1))
        q=lambda a:int(a[np.argmax(tie[a])])
        winner=q(np.where(score==score.max())[0])
        need=[]
        cost=[]
        for i in range(n):
            hi=score[X[:,i]==1].max()
            lo=score[X[:,i]==0].max()
            arg=q(np.where((score==hi)&(X[:,i]==1))[0])
            other=q(np.where((score==lo)&(X[:,i]==0))[0])
            gap=lo-hi
            required=int(row[i])+int(gap//s.base)+1
            if gap%s.base==0 and tie[arg]>tie[other]:required-=1
            need.append(max(1,required))
            cost.append(touch[arg,i]*s.c)
        ans.append([X[winner],need,cost,edges[winner]])
    return [np.stack(z) for z in zip(*ans)]

def small(dev):
    rng=np.random.default_rng(729)
    total=0
    for e,g in [(economy("tiny"),1),(make_economy(2,4,1,2,2),2),
                (make_economy(2,4,.65,2,1),1),(economy("CHAIN4"),1)]:
        n=e['n_bidders']
        b=np.vstack([rng.integers(0,TICK*2,(8,n)),np.zeros((1,n),int),
                     np.ones((1,n),int),np.full((1,n),TICK//4),
                     rng.integers(0,5,(9,n))*(TICK//8)])
        for k,blind,ll in [(0,False,True),(.5,False,True),(1,False,True),
                           (1,True,True),(.5,False,False),(4,False,True)]:
            s=Solver(e,g,k,blind,dev,local_local=ll)
            bids=s.tensor(b)
            actual=s.solve(bids)
            gold=reference(s,e,b)
            for v,x in zip(actual,gold):np.testing.assert_array_equal(v.cpu().numpy(),x)
            if s.fast:
                slow=Solver(e,g,k,blind,dev,local_local=ll,force_dp=True)
                for v,x in zip(slow.solve(bids),gold):np.testing.assert_array_equal(v.cpu().numpy(),x)
            for i in [0,n-1]:
                for d in (-1,0):
                    varied=bids.clone()
                    varied[:,i]=actual[1][:,i]+d
                    w,t,ex,_=s.solve(varied)
                    assert torch.equal(t[:,i],actual[1][:,i])
                    assert torch.equal(ex[:,i],actual[2][:,i])
                    assert (w[:,i]==(d==0)).all()
            total+=len(b)
    print("PASS brute force: winners, cost, first winning tick, edges, unilateral +/- tests",total,flush=True)

def boundary(dev):
    s=Solver(economy('CHAIN2'),1,1,True,dev)
    b=s.tensor([[0,0,0],[1,1,2],[1,1,3],[0,1,0]])
    w,t,e,edges=s.solve(b)
    assert w.tolist()==[[False]*3,[True,True,False],[False,False,True],[False,True,False]]
    assert t[1].tolist()==[1,1,3]
    assert edges.tolist()==[0,1,0,0]
    h=Hist(s.tensor([[0,1,100,1000]]))
    h.add(s.tensor([[1],[1],[100],[101]]),torch.tensor([[.1],[.2],[.3],[.4]],device=dev,dtype=torch.float64))
    assert h.a.tolist()==[[0,2,1,1,0]]
    assert torch.allclose(h.e.cumsum(1),torch.tensor([[0.,.3,.6,1.,1.]],device=dev,dtype=torch.float64))
    old=torch.tensor([[0.,.1,.2]],device=dev,dtype=torch.float64)
    step=move(old,old*torch.tensor([0.,0.,1.],device=dev),.01)
    assert step[0,1]==0 and ticks(old*1e-15)[0,1]==1
    assert offers(step,torch.tensor([[.51]],device=dev))[0,0]==0
    print('PASS withdrawal, tiny positives, equality, histogram atoms',flush=True)

def historical(dev,n):
    src=Path(__file__).resolve().parent/'fixtures/g1_k1_s0_blind.npz'
    s=Solver(economy('W8'),1,1,True,dev)
    with np.load(src) as a:
        beta=torch.as_tensor(a['beta'],dtype=torch.float64,device=dev)
        vm=torch.as_tensor(a['vmax'],dtype=torch.float64,device=dev)
    d=np.full((32,8),4)
    d[:,[0,-1]]-=1
    d[[0,-1],:]-=1
    cost=s.tensor(d.ravel()).double()/8
    gain=0.
    for _,v,b,w,t,e,edges in batches(s,beta,vm,n,848125,1024,True):
        assert (b[:,:256]>0).all()
        assert (edges==472-112*w[:,256:].sum(1)).all()
        assert (e[:,:256]==cost).all()
        profit=v[:,:256]-cost-b[:,:256].double()/TICK
        gain+=float((-profit*(v[:,:256]<cost)*w[:,:256]).sum())
    gain*=2/(n*256)
    assert abs(gain-.0353144)<(.0002 if n>=131072 else .004)
    print(f'PASS archived W8 blind k=1 exit gain={gain:.8f} n={n}',flush=True)

def w12(dev):
    from experiment import incumbent,grid
    from learning import envelope
    s=Solver(economy('W12'),2,0.,False,dev)
    rng=np.random.default_rng(1207)
    b=s.tensor(rng.integers(1,11000000,(24,869)))
    b[:,864:]*=100
    b[0]=0
    lt,rt=s.solve(b,licence=True)
    w,t,_,_=s.solve(b)
    assert torch.equal(t[:,864:],rt)
    for j in [0,35,36,77,215]:
        ix=s.members[j]
        x=b.clone()
        x[:,ix]=0
        # Clearing every local bid for j must leave its external price unchanged.
        assert torch.equal(lt[:,j],s.solve(x,licence=True)[0][:,j])
        assert torch.equal(lt[:,j],s.solve(x)[1][:,ix[0]])
        for d in [-1,0]:
            x[:,ix[0]]=lt[:,j]+d
            assert (s.solve(x)[0][:,ix[0]]==(d==0)).all()
    v=torch.full((6,),1.9,dtype=torch.float64,device=dev)
    x=torch.linspace(0,1,129,dtype=torch.float64,device=dev)
    beta=.75*v[:,None]*x
    p=grid(v,2000,0,2)
    for prob in [0.,.37,1.]:
        ans=envelope(beta,v,torch.full_like(p,prob,dtype=v.dtype),p,TICK)
        torch.testing.assert_close(ans,beta,atol=1e-12,rtol=0.)
    H=(p.double()/(1.9*TICK)).square()
    ans=envelope(beta,v,H,p,TICK)
    assert (ans[:,1:]>=ans[:,:-1]).all() and (ans<=v[:,None]*x+1e-10).all()
    assert abs(float(ans[0,-1])/1.9-5/6)<.001
    print('PASS W12 external prices, clear rivals and direct win/loss checks; envelope identities',flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--full',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(1)
    if not __debug__:raise RuntimeError('do not use python -O')
    if opt.device.startswith('cuda'):
        torch.cuda.set_device(torch.device(opt.device))
        print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)
    small(opt.device)
    boundary(opt.device)
    w12(opt.device)
    historical(opt.device,131072 if opt.full else 4096)
    print('ALL CHECKS PASSED',flush=True)
