"""Zero-interference W12 four-cell training. Validation remains bidder by bidder."""
import torch

def envelope(beta,scale,opportunity,price_grid,tick):
    """One fixed-point step, not a best-response certificate.

    For a common increasing local schedule beta and normalized type x, the
    continuous-model interim allocation is x^3 H(beta(x)). H is the CDF of the
    licence threshold BEFORE adding the three same-licence bids. Independence
    follows from removing the focal licence from the residual allocation.
    Use the first-price envelope identity and integrate with respect to x^4/4.
    Discrete priorities/rounding are tested by the actual integer auction.
    """
    x=torch.linspace(0,1,beta.shape[1],device=beta.device,dtype=beta.dtype)
    p=(beta*tick).round().long().clamp_min(1)
    j=torch.searchsorted(price_grid,p.contiguous(),right=True)-1
    H=opportunity.gather(1,j.clamp_min(0))
    integral=((H[:,1:]+H[:,:-1])*.125*(x[1:]**4-x[:-1]**4)).cumsum(1)
    win=H[:,1:]*x[1:]**3
    # Where no win was observed the schedule is unidentified. Retain 3v/4.
    y=torch.where(win>0,x[1:]-integral/win.clamp_min(1e-100),.75*x[1:])
    y=torch.minimum(x[1:],torch.maximum(.75*x[1:],y))
    return scale[:,None]*torch.cat((torch.zeros_like(y[:,:1]),y),1).cummax(1).values

def strip_target(s,vm,beta,hist,regional,nv,tick):
    if s.md.g!=2 or s.md.n_local!=864 or s.L!=216 or s.c!=0:
        raise ValueError('unsupported strip layout')
    # Six strips of twelve columns, each with 36 licences and 144 local bidders.
    H=hist.a[:,:-1].cumsum(1)/hist.mass
    local=envelope(beta[:864:144],vm[:864:144],H,hist.b,tick)
    return torch.cat((local.repeat_interleave(144,dim=0),regional.fit(vm[864:],nv)),0)
