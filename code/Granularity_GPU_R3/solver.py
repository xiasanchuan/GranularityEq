"""Fixed-point WDP for the strip economies. Adapted from ge_tropical.py (MIT).
Public interface: bids are integer ticks. need is the smallest winning tick.
All calculations of WDP scores, ties and edge counts are integer operations.
"""
import math
import itertools
import numpy as np
import torch
from ge_model import build_model, make_economy

TICK = 10_000_000
NEG = -(1 << 58)
PRESETS = {"W8": (8,32,8,4), "W12": (12,72,24,12), "tiny": (2,4,2,1)}
def economy(name, alpha=1., rho=1., seed=0):
    if name.startswith("CHAIN"):
        n=int(name[5:])
        w,n,l,h=1,n,n,n
    else:
        w,n,l,h=PRESETS[name]
    return make_economy(w,n,rho,l,h,alpha,seed)

def make_plan(model):
    """Sweep bookkeeping: for step t (adding variable order[t]) the tensor dims before
    elimination, the earlier neighbours, and the variables that can be maximised out."""
    order = [int(v) for v in model.order]
    pos = {v: t for t, v in enumerate(order)}
    nbrs = {v: set() for v in order}
    for (u, v) in model.pairs:
        nbrs[u].add(v)
        nbrs[v].add(u)
    last = {v: max([pos[v]] + [pos[u] for u in nbrs[v]]) for v in order}
    live, steps = [], []
    for t, i in enumerate(order):
        dims = live + [i]
        nb = [j for j in live if j in nbrs[i]]
        elim = [v for v in dims if last[v] <= t]
        live = [v for v in dims if last[v] > t]
        steps.append(dict(i=i, dims=dims, nb=nb, elim=elim, live=list(live)))
    if live:
        raise RuntimeError("plan error: variables left on the frontier")
    return steps


def plan_stats(model, steps=None):
    """Contraction width and work of the sweep (python ints, no overflow)."""
    steps = steps if steps is not None else make_plan(model)
    K = [int(k) for k in model.K]
    sizeA = [math.prod(K[v] for v in s["dims"]) for s in steps]
    sizeL = [math.prod(K[v] for v in s["live"]) for s in steps]
    return dict(n_var=len(K), n_steps=len(steps),
                max_frontier_vars=max(len(s["dims"]) for s in steps),
                maxA=max(sizeA), log2_maxA=math.log2(max(sizeA)),
                work=sum(sizeA),            # table entries touched by one sweep (entry-steps)
                store=sum(sizeL))           # entries of the stored backward messages



class Solver:
    def __init__(self,econ,g,kappa,blind,device,local_local=True,force_dp=False):
        self.dev=torch.device(device)
        self.md=m=build_model(econ,g,kappa,local_local=local_local)
        self.L=m.n_lv
        self.n=m.n_var
        self.c=kappa*m.u0
        self.cost=0 if blind else round(2*self.c*TICK)
        if not blind and abs(self.cost-2*self.c*TICK)>1e-6:
            raise ValueError("edge cost not representable in ticks")
        # Secondary objective: prefer smaller total positive priority penalties.
        # Every zero bid is strictly worse than dropping that assignment.
        weights=np.random.default_rng(92631).permutation(8192)[:self.n]+1
        if m.W==1 and m.n_regional==1:
            weights[-1]=weights[:-1].sum()+1
        self.base=int(weights.sum()+1)
        if self.n>900 or self.base*2600*TICK >= -NEG//2:
            raise ValueError("unsupported size for fixed point")
        self.rank=self.tensor(weights)
        self.pair=self.cost*self.base
        self.members=self.tensor(m.members)
        self.lv=self.tensor(m.loc_var)
        self.ids=torch.arange(m.n_local,device=self.dev)
        edges=[(i,j,int(s[1,1])) for (i,j),(h,s) in m.pairs.items() if s[1,1]]
        hard=[(i,j) for (i,j),(h,s) in m.pairs.items() if h[1,1]]
        self.h1,self.h2=self.tensor(np.array(hard,dtype=int).reshape(-1,2).T)
        both=edges+[(j,i,k) for i,j,k in edges]
        self.src,self.dst,self.mult=self.tensor(np.array(both,dtype=int).reshape(-1,3).T)
        self.fast=(self.cost==0 and not force_dp)
        self.stats=plan_stats(m)
        if self.fast:
            self._masks(econ)
        else:
            self.steps=[]
            for st in make_plan(m):
                i,ds=st['i'],st['dims']
                d=len(ds)
                pair=torch.zeros([1]*d+[2],dtype=torch.long)
                near=[]
                for j in st["nb"]:
                    ax=ds.index(j)+1
                    hard,edge=m.pairs[j,i]
                    size=[1]*(d+1)
                    size[ax]=size[-1]=2
                    if hard[1,1]:
                        val=NEG
                    else:
                        val=-int(edge[1,1])*self.pair
                        near.append((j,int(edge[1,1]),tuple(a for a in range(1,d) if a!=ax)))
                    pair=pair+torch.tensor([[0,0],[0,val]],dtype=torch.long).reshape(size)
                elim=tuple(1+ds.index(x) for x in st['elim'])
                shape=(-1,)+tuple(1 if x in st['elim'] else 2 for x in ds)
                self.steps.append((i,d,pair.to(self.dev),near,elim,shape))

    def tensor(self,x):
        return torch.as_tensor(x,dtype=torch.long,device=self.dev)

    def _masks(self,econ):
        # Independently enumerate the 13 (W12) or 34 (W8) regional packings.
        # Each licence can be left to its top positive bidder iff uncovered.
        m=self.md
        if m.n_regional>10:raise ValueError("too many regional masks")
        cover=np.zeros((m.n_regional,self.L),int)
        for (i,j),(hard,_) in m.pairs.items():
            if hard[1,1] and min(i,j)<self.L:
                cover[max(i,j)-self.L,min(i,j)]=1
        z=np.array(list(itertools.product((0,1),repeat=m.n_regional)),int)
        for (i,j),(hard,_) in m.pairs.items():
            if hard[1,1] and min(i,j)>=self.L:
                z=z[z[:,i-self.L]+z[:,j-self.L]<=1]
        elig=np.concatenate([z@cover==0,z.astype(bool)],axis=1)
        patterns,idx=np.unique(elig.T,axis=0,return_inverse=True)
        self.inmask=torch.as_tensor(elig,device=self.dev)
        self.pattern=torch.as_tensor(patterns,device=self.dev)
        self.idx=self.tensor(idx.ravel())
        self.reg_lists=[self.tensor(np.flatnonzero(row)) for row in z]
        self.group=[self.tensor(np.flatnonzero(col)) for col in cover]

    def _simple(self,u):
        active=u>0
        local=u[:,:self.L].clamp_min(0)
        gain=u[:,self.L:]
        if self.group:
            gain=gain-torch.stack([local.index_select(1,ix).sum(1) for ix in self.group],1)
        scores=torch.stack([gain.index_select(1,ix).sum(1) for ix in self.reg_lists],1)
        scores=scores+local.sum(1,keepdim=True)
        best,choice=scores.max(1)
        allow=self.inmask[choice]
        win=allow & active
        x=scores[:,None,:]
        inside=x.masked_fill(~self.pattern,NEG)
        yes,which=inside.max(2)
        no=x.masked_fill(self.pattern,NEG).amax(2)
        # Forcing an inactive local in a free block drops its contribution of zero.
        # Forcing a regional removes its own packed bid from the best such mask.
        free=yes[:,self.idx[:self.L]]-local
        skip=torch.maximum(free,no[:,self.idx[:self.L]])
        delta=torch.cat((skip-free,no[:,self.idx[self.L:]]-yes[:,self.idx[self.L:]]+u[:,self.L:]),1)
        ambiguity=(inside==yes[:,:,None]).sum(2).gt(1).any(1)
        incident=torch.zeros_like(u)
        if self.c:
            # For every directed edge, select the neighbour from the *same*
            # best regional mask conditional on the focal assignment winning.
            code=which[:,self.idx[self.src]]
            neighbour=self.inmask[code,self.dst] & active[:,self.dst]
            incident.scatter_add_(1,self.src.expand_as(code),neighbour.long()*self.mult)
        return best,win,delta,incident,ambiguity

    def _dp(self,u):
        # Exact max marginals. A tie in either an actual state or a relevant
        # conditional neighbour state after secondary ranking is a hard error.
        B=u.shape[0]
        G=[None]*(len(self.steps)+1)
        G[-1]=u.new_zeros(B)
        un=torch.stack([torch.zeros_like(u),u],2)
        for t in range(len(self.steps)-1,-1,-1):
            i,d,pair,_,_,shape=self.steps[t]
            a=un[:,i].reshape((-1,)+(1,)*(d-1)+(2,))
            G[t]=(G[t+1].reshape(shape)+(pair+a)).amax(-1)
        best=G[0]
        F=u.new_zeros(B)
        delta=torch.empty_like(u)
        win=torch.empty_like(u,dtype=torch.bool)
        inc=torch.zeros_like(u)
        bad=torch.zeros_like(best,dtype=torch.bool)
        for t,(i,d,pair,near,elim,shape) in enumerate(self.steps):
            a=un[:,i].reshape((-1,)+(1,)*(d-1)+(2,))
            A=F.unsqueeze(-1)+(pair+a)
            F=A.amax(elim) if elim else A
            S=A+G[t+1].reshape(shape)
            G[t+1]=None
            Z=S.amax(tuple(range(1,d))) if d>1 else S
            bad |= (Z[:,0]==Z[:,1]) | (Z.amax(1)!=best)
            win[:,i]=Z[:,1]>Z[:,0]
            delta[:,i]=Z[:,0]-Z[:,1]+u[:,i]
            for j,w,axes in near:
                p=S.amax(axes) if axes else S
                # Each variable is binary. Equal values imply ambiguous conditional costs.
                bad |= (p[:,1,1]==p[:,0,1]) | (p[:,1,1]==p[:,1,0])
                inc[:,i]+=(p[:,1,1]>p[:,0,1]).long()*w
                inc[:,j]+=(p[:,1,1]>p[:,1,0]).long()*w
        return best,win,delta,inc,bad

    @torch.no_grad()
    def solve(self,bids,licence=False):
        if bids.dtype!=torch.long or bids.ndim!=2 or bids.shape[1]!=self.md.n_bidders:
            raise ValueError("expected [batch,bidder] int64 ticks")
        m=self.md
        if m.g==1:
            first=bids[:,:m.n_local]
            raw=bids
        else:
            pad=torch.cat((bids,bids.new_full((len(bids),1),-1)),1)
            choices=pad[:,self.members]
            first,arg=choices.max(2)
            lead=self.members.expand(len(bids),-1,-1).gather(2,arg.unsqueeze(2)).squeeze(2)
            other=choices.scatter(2,arg.unsqueeze(2),-1)
            second,sidx=other.max(2)
            runner=self.members.expand(len(bids),-1,-1).gather(2,sidx.unsqueeze(2)).squeeze(2)
            raw=torch.cat((first,bids[:,m.n_local:]),1)
        if (bids.amin()<0).item() or raw.sum(1).amax().item()>2600*TICK:
            raise ValueError("bid outside fixed point range")
        u=raw*self.base-self.rank
        val,win,delta,inc,bad=(self._simple(u) if self.fast else self._dp(u))
        # bid*base - rank must strictly exceed delta.
        gap=delta+self.rank
        need=torch.div(gap,self.base,rounding_mode="floor").add_(1).clamp_min_(1)
        # Recount every edge directly from a single feasible winner vector.
        violation=(win[:,self.h1]&win[:,self.h2]).any(1)
        cost=torch.zeros_like(u)
        cost.scatter_add_(1,self.src.expand(len(bids),-1),win[:,self.dst].long()*self.mult)
        twice=(cost*win).sum(1)
        bad |= violation | ((u*win).sum(1)-self.pair*(twice//2)!=val)
        bad |= ((raw>=need)!=win).any(1) | ((raw==0)&win).any(1)
        if self.c:
            bad |= ((cost!=inc)&win).any(1)
        if bad.any().item():
            raise ArithmeticError("inconsistent allocation, secondary tie or edge count; refusing sample")
        # Winning price before accounting for rivals in the same licence.
        # The focal licence's highest bid has already cancelled in delta.
        if licence:
            if m.g!=2 or self.c!=0:raise ValueError("licence prices only used for g=2, k=0")
            return need[:,:self.L],need[:,self.L:]
        if m.g!=1:
            top=lead[:,self.lv]==self.ids
            rival=torch.where(top,second[:,self.lv],first[:,self.lv])
            rid=torch.where(top,runner[:,self.lv],lead[:,self.lv])
            target=torch.maximum(need[:,self.lv],rival+(rid<self.ids).long())
            need=torch.cat((target,need[:,self.L:]),1)
            inc=torch.cat((inc[:,self.lv],inc[:,self.L:]),1)
            win=torch.cat((top&win[:,self.lv],win[:,self.L:]),1)
            if not torch.equal(win,bids>=need):raise ArithmeticError("within-licence tie mismatch")
        return win,need,inc.double()*self.c,twice//2
