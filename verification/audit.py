"""Rebuild the evidence tables from individual jobs. Python 3.10+, standard library."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib
HERE=Path(__file__).resolve().parent
P=HERE.parent
R=P/'results'/'eq_out'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(name,rows):
    with (HERE/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def eps(r):return max(r['eps_local_abs'],r['eps_regional_abs'])
def group(r):
    if 'wdp' not in r:return
    if r['wdp']!='aware' or not r['local_local'] or r['reserve_kappa']:return
    d=r['source'].split('/')[0]
    if d=='W8_lam':return 'W8'
    if d=='W8_alpha':return 'W8_a'+str(r['alpha'])
    if d=='W8_rho':return 'W8_sparse'+str(r['seed'])
    if d=='W12':return 'W12'
def interval(rs,key):
    for i,row in enumerate(rs):
        if row[key]>=0:
            assert i>0
            a,b=rs[i-1],row
            x,y=a['lam'],b['lam']
            return (x,y,x-(y-x)*a[key]/(b[key]-a[key]))
    return rs[-1]['lam'],None,None
def main():
    jobs=[]
    for p in sorted(R.rglob('g*.json')):
        r=read(p)
        f=p.relative_to(R)
        r.update(source=f.as_posix(),
                 strategy=p.with_suffix('.npz').exists())
        tol=.01 if f.parts[0].startswith('CHAIN') else .005
        r.update(init=r['learn']['init'],nbins=r['learn']['nbins'],seed_learn=r['learn']['seed_learn'],
                 tolerance=tol,passes_class_grid=(eps(r)<=tol if 'eps_local_abs' in r else None))
        jobs.append(r)
    cols=('source strategy g N kappa alpha rho seed lam wdp local_local reserve_kappa init seed_learn '
          'nbins dtype iters n_eval bid_over_value_local efficiency welfare_eq_per_cell welfare_fb_per_cell '
          'regional_area_eq area_sold_eq eps_local_abs eps_regional_abs eps_local_abs_mc eps_regional_abs_mc '
          'eps_worst_local_abs tolerance passes_class_grid').split()
    compact=lambda r:{k:r.get(k) for k in cols}
    save('jobs',[compact(r) for r in jobs])
    print('jobs, NPZ',len(jobs),sum(r['strategy'] for r in jobs))
    sel=[r for r in jobs if r['source'].startswith('W8_sel/')]
    save('table6',[compact(r) for r in sel])
    chain={}
    for d in ['CHAIN_fine','CHAIN_avg']:
        for r in jobs:
            if not r['source'].startswith(d+'/'):continue
            key=r['N'],r['kappa'],r['wdp'],r['alpha']
            if key not in chain or eps(r)<eps(chain[key]):chain[key]=r
    save('chain_selected',[compact(chain[k]) for k in sorted(chain)])
    print('selected chain, failed',len(chain),sum(not r['passes_class_grid'] for r in chain.values()))
    edges=[]
    for r in jobs:
        if r['g']!=1 or r.get('wdp')!='blind' or r['rho']!=1 or r['W']==1:continue
        w,n,l=r['W'],r['N'],r['ell']
        f=r['interference_over_gross_eq']
        per=r['welfare_eq_per_cell']
        actual=per*f/(1-f)
        full=r['kappa']/4*((2*w*n-w-n)-(2*w*l-w-l)*r['regional_winners_eq'])/(w*n)
        # Even treating every unfilled cell as removing four boundary edges.
        floor=full-r['kappa']*max(0,1-r['area_sold_eq'])
        edges.append(dict(source=r['source'],sold=r['area_sold_eq'],regionals=r['regional_winners_eq'],
                     recorded_cost=actual,full_cost=full,min_cost_if_feasible=floor,shortfall=floor-actual,
                     reported_welfare=per,fixed_gross_full_coverage_check=per+actual-full,
                     grid_gap=r['eps_local_abs'],mc_gap=r['eps_local_abs_mc']))
    save('edges',edges)
    groups=defaultdict(list)
    for r in jobs:
        if group(r):groups[group(r),r['kappa']].append(r)
    comparison=[]
    wedges=[]
    for (label,k),rs in sorted(groups.items()):
        for r in rs:
            r['rev']=r['revenue_eq_over_fb']*r['welfare_fb_per_cell']
        sub=[]
        for lam in sorted(set(r['lam'] for r in rs)):
            s=[r for r in rs if r['lam']==lam or r['g']==1]
            assert sorted(r['g'] for r in s)==([1,2,3,4,6,12] if label=='W12' else [1,2,4])
            item=dict(economy=label,kappa=k,lam=lam)
            for tag,y in [('eq','welfare_eq_per_cell'),('fb','welfare_fb_per_cell'),('rev','rev')]:
                z=sorted(s,key=lambda r:(-r[y],r['g']))
                a,b=z[:2]
                fine=next(r for r in z if r['g']==1)
                coarse=next(r for r in z if r['g']>1)
                item.update({tag+'_g':a['g'],tag+'_runner':b['g'],tag+'_margin':a[y]-b[y],
                         tag+'_coarse_minus_fine':coarse[y]-fine[y],tag+'_best_coarse':coarse['g'],
                         tag+'_winner_worst_local':a['eps_worst_local_abs']})
            sub.append(item)
        comparison.extend(sub)
        x,y,e=interval(sub,'eq_coarse_minus_fine')
        u,v,b=interval(sub,'fb_coarse_minus_fine')
        wedges.append(dict(economy=label,kappa=k,eq_lo=x,eq_hi=y,eq_interp=e,fb_lo=u,fb_hi=v,fb_interp=b,
                      width_or_lower=(b if b is not None else u)-e,censored=b is None,
                      observed_disagreement=sum(i['eq_g']>1 and i['fb_g']==1 for i in sub),
                      grid_points=len(sub)))
    chosen=[r for rs in groups.values() for r in rs]
    print('sweep jobs, failed class, failed worst local',len(chosen),sum(eps(r)>.005 for r in chosen),
          sum(r['eps_worst_local_abs']>.005 for r in chosen))
    print('points and revenue orders',len(comparison),Counter((r['rev_g']>r['eq_g'])-(r['rev_g']<r['eq_g']) for r in comparison))
    print('winner worst local failures',[(r['economy'],r['kappa'],r['lam']) for r in comparison if r['eq_winner_worst_local']>.005])
    save('comparisons',comparison)
    save('wedges',wedges)
if __name__=='__main__':main()
