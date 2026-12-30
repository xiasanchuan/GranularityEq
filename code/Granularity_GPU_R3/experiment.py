"""Independent fitting and held-out incentive evaluation. GPU training, CPU RNG."""
import os,time,json,platform,socket,hashlib
from pathlib import Path
import torch
import numpy as np
from solver import Solver,TICK,economy
from learning import strip_target

D=torch.float64
def atomic_npz(p,**a):
    tmp=p.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:np.savez_compressed(f,**a)
    os.replace(tmp,p)

def atomic_json(p,obj):
    tmp=p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    os.replace(tmp,p)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

from report import code_id

def ticks(x):
    # Keep every strictly positive bid positive even below one tick.
    return torch.where(x>0,(x*TICK).round().long().clamp_min_(1),0)

def offers(beta,u,legacy=False):
    x=u*(beta.shape[1]-1)
    j=x.long().clamp_max(beta.shape[1]-2)
    a=beta.gather(1,j.T).T
    b=beta.gather(1,(j+1).T).T
    y=a+(b-a)*(x-j)
    if not legacy:
        # Zero-valued knots denote exit. Participation starts at the first
        # positive type knot, avoiding an artificial positive tail below it.
        y=torch.where((a==0)&(x-j<1),0.,y)
    return ticks(y)

def move(beta,target,eta):
    # Payoff jumps at withdrawal. Damping applies only to continuing bidders.
    y=torch.where((target==0)|(beta==0),target,(1-eta)*beta+eta*target)
    return y.cummax(1).values

def grid(vm,n,k,g,augmented=True):
    p=(vm[:,None]*torch.linspace(0,1,n+1,dtype=D,device=vm.device)*TICK).round().long()
    if augmented:
        # A first positive tick, small positive bids, and jumps at exact
        # multiples of the two-sided edge cost. Duplicates have equal utility.
        small=[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000]
        h=round(k*TICK/4*g)
        small+= [j*h+z for j in range(1,5) for z in (-1,0,1) if j*h+z>0]
        extra=torch.tensor(small,device=vm.device).expand(len(vm),-1)
        p=torch.cat((p,torch.minimum(extra,p[:,-1:])),1).sort(1).values
    return p.contiguous()

class Hist:
    """Bucket by first winning bid, including priority at equality. No CDF interpolation."""
    def __init__(self,b):
        self.b=b
        self.a=torch.zeros((len(b),b.shape[1]+1),dtype=D,device=b.device)
        self.e=torch.zeros_like(self.a)
        self.mass=0.
    def add(self,t,e):
        j=torch.searchsorted(self.b,t.T.contiguous())
        self.a.scatter_add_(1,j,torch.ones_like(e.T,dtype=D))
        self.e.scatter_add_(1,j,e.T)
        self.mass+=len(t)
    def decay(self):
        self.a.mul_(.5)
        self.e.mul_(.5)
        self.mass*=.5
    def fit(self,vm,nv):
        H=self.a[:,:-1].cumsum(1)/self.mass
        J=self.e[:,:-1].cumsum(1)/self.mass
        types=vm[:,None]*torch.linspace(0,1,nv,device=vm.device,dtype=D)
        result=[]
        chunk=max(1,min(128,8_000_000//(nv*self.b.shape[1])))
        for i in range(0,len(vm),chunk):
            s=slice(i,i+chunk)
            b=self.b[s].double()/TICK
            # Bid zero always gives zero. A bid above value cannot improve it.
            pay=(types[s,:,None]-b[:,None,:])*H[s,None,:]-J[s,None,:]
            j=pay.argmax(2)
            result.append(b.gather(1,j))
        return torch.cat(result).cummax(1).values

def incumbent(solver,beta,u,legacy=False):
    if solver.md.g!=2 or legacy:return offers(beta,u,legacy)
    # Local bids rise from the origin at g=2. Regionals retain explicit withdrawal.
    m=solver.md.n_local
    return torch.cat((offers(beta[:m],u[:,:m],True),offers(beta[m:],u[:,m:])),1)

def batches(solver,beta,vm,count,seed,bs,legacy=False):
    rng=np.random.default_rng(seed)
    done=0
    while done<count:
        size=min(bs,count-done)
        u=torch.from_numpy(rng.random((size,len(vm)))).to(vm.device)
        b=incumbent(solver,beta,u,legacy)
        w,t,e,edges=solver.solve(b)
        yield u,u*vm,b,w,t,e,edges
        done+=size

def utilities(b,t,v,e):
    return (v-b.double()/TICK-e)*(b>=t)

def train(s,vm,c,out,bs):
    path=out/'checkpoint.npz'
    nv=c['nv']
    beta=vm[:,None]*torch.linspace(0,1,nv,device=s.dev,dtype=D)
    grouped=c['g']==2
    if grouped:
        beta[:864]*=.75
        if not torch.equal(s.lv//36,torch.arange(864,device=s.dev)//144):
            raise ValueError('licence/strip ordering')
        hist=Hist(grid(vm[:864:144],c['bins'],0,2))
        regional=Hist(grid(vm[864:],c['bins'],0,2))
    else:hist=Hist(grid(vm,c['bins'],0,1))
    history=[]
    if path.exists():
        with np.load(path,allow_pickle=False) as q:
            beta=torch.from_numpy(q['beta']).to(s.dev)
            hist.a.copy_(torch.from_numpy(q['a']))
            hist.e.copy_(torch.from_numpy(q['e']))
            hist.mass=float(q['mass'])
            if grouped:
                regional.a.copy_(torch.from_numpy(q['regional']))
                regional.mass=float(q['regional_mass'])
            history=json.loads(str(q['history']))
        print('Resume at iteration',len(history)+1,flush=True)
    for it in range(len(history),c['iters']):
        start=time.time()
        hist.decay()
        if grouped:
            regional.decay()
            rng=np.random.default_rng([12,c['seed'],it])
            for first in range(0,c['samples'],bs):
                n=min(c['samples']-first,bs)
                u=torch.from_numpy(rng.random((n,len(vm)))).to(s.dev)
                lt,rt=s.solve(incumbent(s,beta,u),licence=True)
                lt=lt.reshape(n,6,36).transpose(1,2).reshape(-1,6)
                hist.add(lt,torch.zeros_like(lt,dtype=D))
                regional.add(rt,torch.zeros_like(rt,dtype=D))
            br=strip_target(s,vm,beta,hist,regional,nv,TICK)
        else:
            for _,_,_,_,t,e,_ in batches(s,beta,vm,c['samples'],[12,c['seed'],it],bs):
                hist.add(t,e)
            br=hist.fit(vm,nv)
        eta=max(.02,.5/(1+it/8))
        updated=move(beta,br,eta)
        change=float(((updated-beta).abs()/vm[:,None]).mean())
        changes=((updated-beta).abs()/vm[:,None])
        beta=updated
        row=dict(iteration=it+1,mean_change=change,local_change=float(changes[:864].mean()),regional_change=float(changes[864:].mean()),eta=eta,seconds=round(time.time()-start,3))
        history.append(row)
        print(f"train {it+1}/{c['iters']} change={change:.6g} seconds={row['seconds']}",flush=True)
        if (it+1)%5==0 or it+1==c['iters']:
            atomic_npz(path,beta=beta.cpu().numpy(),a=hist.a.cpu().numpy(),
                       e=hist.e.cpu().numpy(),mass=hist.mass,history=json.dumps(history),
                       regional=regional.a.cpu().numpy() if grouped else np.empty(0),
                       regional_mass=regional.mass if grouped else 0.)
    return beta,history

def alternative(s,vm,beta,c,bs,legacy):
    hh={name:Hist(grid(vm,n,c['k'],c['g'],plus)) for name,n,plus in
        [('grid400',400,False),('grid2000',2000,False),('fine',4000,True)]}
    for _,_,_,_,t,e,_ in batches(s,beta,vm,c['fit'],[23,3],bs,legacy):
        for z in hh.values():z.add(t,e)
    alts={k:h.fit(vm,129) for k,h in hh.items()}
    if c['g']==2:
        # Supplement the individual tests with a pooled bid response. Never
        # pool evaluation gains, which remain indexed by the deviating bidder.
        h=hh['fine']
        ph=Hist(h.b[:864:144].contiguous())
        ph.a.copy_(h.a[:864].reshape(6,144,-1).sum(1))
        ph.mass=h.mass*144
        alts['pooled']=torch.cat((ph.fit(vm[:864:144],129).repeat_interleave(144,0),alts['fine'][864:]))
        alts['linear75']=alts['fine'].clone()
        alts['linear75'][:864]=.75*vm[:864,None]*torch.linspace(0,1,129,dtype=D,device=s.dev)
    return alts

def evaluate(s,ref,vm,beta,alts,c,bs,legacy):
    m=s.md.n_local
    cells=s.md.W*s.md.N
    # The same held-out value profiles are used for every rule and precision.
    n=c['eval']
    sides={'local':slice(0,m),'regional':slice(m,None)}
    names=list(alts)+['exit']
    shape=(len(names),len(vm))
    z=lambda *sh:torch.zeros(sh,dtype=D,device=s.dev)
    total,ss=z(*shape),z(*shape)
    byclass={k:z(len(names),2) for k in sides}
    metrics={}
    bid,util,winp,paid,borne=[z(len(vm)) for _ in range(5)]
    profiles=[]
    for u,v,b,w,t,e,edges in batches(s,beta,vm,n,[34,3],bs,legacy):
        cur=utilities(b,t,v,e)
        cash=b.double()/TICK
        util+=cur.sum(0)
        winp+=w.sum(0)
        bid+=cash.sum(0)
        paid+=(cash*w).sum(0)
        borne+=(e*w).sum(0)
        weq=(w*v).sum(1)-2*s.c*edges
        rev=(cash*w).sum(1)
        if not torch.allclose(cur.sum(1)+rev,weq,rtol=1e-10,atol=1e-9):
            raise ArithmeticError('payoffs do not balance')
        # First best evaluated using the physical cost even for a blind auction.
        fw,_,_,fe=ref.solve(ticks(v))
        fb=(fw*v).sum(1)-2*s.c*fe
        if (weq-fb>len(vm)*2/TICK).any().item():
            raise ArithmeticError('reported welfare exceeds truthful optimum')
        profiles.append(torch.stack((weq/cells,fb/cells,rev/cells,edges.double(),w[:,m:].sum(1).double()),1).cpu().numpy())
        for j,name in enumerate(names):
            if name=='exit':
                # Feasible type-only exit: calibrated by fitted fine BR.
                d=torch.where(offers(alts['fine'],u)==0,0,b)
            elif name in ('linear75','pooled'):
                d=incumbent(s,alts[name],u)
            else:d=offers(alts[name],u)
            delta=(utilities(d,t,v,e)-cur)/(vm*.5)
            total[j]+=delta.sum(0)
            ss[j]+=(delta**2).sum(0)
            for lab,sel in sides.items():
                a=delta[:,sel].mean(1)
                byclass[lab][j,0]+=a.sum()
                byclass[lab][j,1]+=(a*a).sum()
    def means(x,xx):
        a=x/n
        return a,((xx/n-a*a).clamp_min(0)/(n-1)).sqrt()
    gain,se=means(total,ss)
    data=np.concatenate(profiles)
    metrics['n_eval']=n
    for i,key in enumerate(('welfare_eq_per_cell','welfare_fb_per_cell','revenue_per_cell','edges','regional_winners_eq')):
        metrics[key]=float(data[:,i].mean())
        metrics[key+'_se']=float(data[:,i].std(ddof=1)/np.sqrt(n))
    metrics.update(efficiency=metrics['welfare_eq_per_cell']/metrics['welfare_fb_per_cell'],
                   bid_over_value_local=float((bid[:m]/vm[:m]).mean()*2/n),
                   area_sold_eq=float((winp[:m].sum()*c['g']**2+winp[m:].sum()*s.md.W*s.md.meta['ell'])/(cells*n)),
                   interference_per_cell=float(2*s.c*metrics['edges']/cells))
    check={}
    for lab,sel in sides.items():
        mu,err=means(byclass[lab][:,0],byclass[lab][:,1])
        check[lab]={}
        for j,name in enumerate(names):
            g=gain[j,sel]
            k=int(g.argmax())
            check[lab][name]=dict(mean=float(mu[j]),se=float(err[j]),worst=float(g[k]),
                                   worst_id=k+(m if lab=='regional' else 0),
                                   worst_se=float(se[j,sel][k]))
        metrics['gain_'+lab]=float(mu.max().clamp_min(0))
        metrics['worst_'+lab]=float(gain[:,sel].max().clamp_min(0))
        metrics['over_'+lab]=int((gain[:,sel].amax(0)>.005).sum())
    metrics['screen']='REVIEW' if max(metrics['worst_local'],metrics['worst_regional'])>.005 else 'BELOW_GRID_SCREEN'
    metrics['deviations']=check
    arrays=dict(beta=beta,vmax=vm,U_mc=util/n,win_eq=winp/n,mean_bid=bid/n,paid=paid/n,borne=borne/n,
                gains=gain,gain_se=se,**{'strategy_'+k:v for k,v in alts.items()})
    arrays={k:v.cpu().numpy() for k,v in arrays.items()}
    arrays.update(deviations=np.array(names),samples=data,columns=np.array(['welfare','first_best','revenue','edges','regionals']))
    return metrics,arrays

def confirm(s,beta,vm,alts,c,bs,metrics,arrays):
    # Neither the winner of the deviation search nor the policy is changed here.
    picks={}
    for group,ds in metrics['deviations'].items():
        name=max(ds,key=lambda k:ds[k]['worst'])
        picks[group]=(name,ds[name]['worst_id'])
    chunk=[]
    for u,v,b,w,t,e,_ in batches(s,beta,vm,c['confirm'],[45,3],bs):
        cols=[(v*w).sum(1)/864]
        for name,i in picks.values():
            if name=='exit':
                trial=offers(alts['fine'][i:i+1],u[:,i:i+1]).squeeze(1)
                alt=torch.where(trial==0,0,b[:,i])
            else:
                linear=name in ('pooled','linear75') and i<864
                alt=offers(alts[name][i:i+1],u[:,i:i+1],linear).squeeze(1)
            def util(bid):return utilities(bid,t[:,i],v[:,i],e[:,i])
            cols.append(2*(util(alt)-util(b[:,i]))/vm[i])
        chunk.append(torch.stack(cols,1).cpu().numpy())
    z=np.concatenate(chunk)
    arrays['confirmation']=z
    arrays['confirmation_columns']=np.array(['welfare','local_gain','regional_gain'])
    metrics['confirmation']={}
    for col,(group,(action,i)) in enumerate(picks.items(),1):
        a=z[:,col]
        metrics['confirmation'][group]=dict(action=action,bidder=i,gain=float(a.mean()),
              se=float(a.std(ddof=1)/np.sqrt(len(a))))
    metrics['n_confirm']=len(z)

@torch.no_grad()
def experiment(c,out,dev,legacy_path=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    cfg=dict(c,code=code_id(),legacy_hash=sha(legacy_path) if legacy_path else None)
    config=out/'config.json'
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise ValueError('incompatible experiment, use a fresh --out')
    atomic_json(config,cfg)
    econ=economy(c['map'])
    m=econ['n_local']
    vmax=econ['vmax'].copy()
    vmax[:m]*=1+c['lam']*(c['g']**2-1)
    vm=torch.as_tensor(vmax,device=dev,dtype=D)
    s=Solver(econ,c['g'],c['k'],c['blind'],dev,local_local=c.get('local_local',True))
    ref=Solver(econ,c['g'],c['k'],False,dev) if c['blind'] else s
    free=torch.cuda.mem_get_info(s.dev)[0] if s.dev.type=='cuda' else 1<<30
    def capacity(x):
        cost=8*(x.stats['store']+12*x.stats['maxA']) if not x.fast else 0
        limit=min(c['batch'],int(.45*free/(cost+x.n*640)))
        return max(1, limit // (2**int(os.environ.get('GE_RETRY','0'))))
    bs=capacity(s)
    eval_bs=min(bs,capacity(ref))
    print('job',cfg,'train/fit batch',bs,'eval batch',eval_bs,flush=True)
    if legacy_path is not None:raise ValueError("R3 requires fresh training")
    if c['k']!=0 or c['blind'] or c['map']!='W12':raise ValueError('R3 only supports W12 at k=0')
    legacy=False
    beta,history=train(s,vm,c,out,bs)
    if (not torch.isfinite(beta).all() or (beta.diff(dim=1)<0).any() or
            (beta<0).any() or (beta>vm[:,None]*torch.linspace(0,1,c['nv'],dtype=D,device=s.dev)+1e-9).any()):
        raise ValueError('invalid final bids')
    print('Fitting deviations on independent draws',flush=True)
    alts=alternative(s,vm,beta,c,bs,legacy)
    print('Held-out evaluation',flush=True)
    metrics,arrays=evaluate(s,ref,vm,beta,alts,c,eval_bs,legacy)
    print('Confirming fixed deviations on a separate sample',flush=True)
    confirm(s,beta,vm,alts,c,eval_bs,metrics,arrays)
    arrays.update({k:econ[k] for k in ('loc_row','loc_col','reg_start')})
    atomic_npz(out/'strategies.npz',**arrays)
    metrics.update(config=cfg,seconds=time.time()-start,history=history,device=str(dev),host=socket.gethostname(),
                   train_batch=bs,eval_batch=eval_bs,ticks_per_unit=TICK,
                   seed_fitting=[23,3],seed_held_out=[34,3],seed_confirm=[45,3],priority_base=s.base,
                   gpu=torch.cuda.get_device_name(s.dev) if s.dev.type=='cuda' else None,
                   python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                   cuda=torch.version.cuda,sha256=sha(out/'strategies.npz'))
    atomic_json(out/'result.json',metrics)
    print('DONE',metrics['screen'],metrics['efficiency'],flush=True)
    return metrics
