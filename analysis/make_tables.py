"""Reconstruct Tables 1–7 and Supplementary Table S1 from experiment outputs and verify printed values."""
from pathlib import Path
import csv, json, math, re, argparse
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/'verification'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def record(name):
    return json.loads((root/'results'/name).read_bytes())
def emit(number,columns,rows,formatted):
    name='table_S1' if number=='S1' else f'table_{number:02}'
    target=output/(name+'.csv')
    header=columns.split()
    with target.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        for r in rows:
            assert len(r)==len(header)
            writer.writerow(r)
    text=(root/'tables'/(name+'.tex')).read_text('utf8')
    body=text.split(r'\midrule')[1].split(r'\bottomrule')[0]
    paper=[line for line in body.splitlines() if '&' in line]
    assert len(formatted)==len(paper)
    for i,(line,nums) in enumerate(zip(paper,formatted)):
        line=line.split('&',1)[1] if number in (1,3,4,5,7,'S1') else line
        line=line.replace(r'\multicolumn{3}{c}','')
        values=re.findall(r'[-+]?\d+(?:\.\d+)?',line)
        if [float(n) for n in values]!=[float(n) for n in nums]:
            raise ValueError((name,i+1,values,nums))
    print(name,len(rows),'CSV rows,',len(paper),'printed rows verified')
def fmt(*args,n=5):return [f'{float(x):.{n}f}' for x in args]
def build():
    pairs={(int(r['seed']),float(r['lam'])):r for r in read('R3/pairs.csv')}
    areas={(int(r['seed']),float(r['lam'])):float(r['local_area']) for r in read('R3/mechanism.csv')}
    prof={(int(r['seed']),float(r['lam'])):r for r in read('R3/profiles.csv')}
    rows=[];out=[]
    for lam in [0,.25,.30,.35]:
        g=2 if lam else 1
        nums=[]
        for s in [1,2]:
            a=areas[s,lam];wins=a*864/(g*g)
            p=pairs.get((s,lam))
            delta=[p[k] for k in ['first_best','welfare','welfare_se']] if p else ['']*3
            cost=-float(delta[0]) if p else ''
            reduction=float(delta[1])+cost if p else ''
            rows.append([g*g,lam if lam else '',s,*delta,wins,100*a,cost,reduction])
            if s==2:continue
            nums=[lam,*fmt(cost,reduction)] if p else []
            if p:nums+=fmt(*delta[1:])
            nums+=fmt(wins,100*a,n=1)
        out.append(nums)
    emit(1,'cells lambda run delta_first_best delta_auction se winners local_area_pct first_best_cost shortfall_reduction',rows,out)
    rows=[];out=[]
    for r in read('paired.csv'):
        g=int(r['g'])
        if g==1:continue
        vals=[r['change'],r['paired_se']]
        rows.append([r['lam'],g,*vals])
        if g==2:out.append([r['lam']])
        out[-1]+=fmt(*vals)
    emit(2,'lambda g delta_auction se',rows,out)
    rows=[];out=[]
    for econ in ['W8','W8_a0.75','W8_a1.5','W8_sparse0','W8_sparse1','W12']:
        nums=[]
        for r in read('wedges.csv'):
            if r['economy']!=econ:continue
            vals=[r[k] for k in ['eq_interp','fb_interp','width_or_lower','censored']]
            rows.append([econ,r['kappa'],*vals])
            if vals[3]=='True':
                nums+=fmt(vals[0],n=3)+[float(r['fb_lo']),math.floor(float(vals[2])*1000)/1000]
            else:nums+=fmt(*vals[:2],n=2)+fmt(vals[2],n=3)
        out.append(nums)
    emit(3,'economy kappa auction_cross first_best_cross width_or_lower_bound censored_at_0.5',rows,out)
    rows=[];out=[]
    for suffix in ['0','0.25','0.5','1','0.5_s0_noLL']:
        tag=suffix if 'noLL' in suffix else suffix+'_s0'
        r=record('eq_out/W12/g1_k'+tag+'.json')
        vals=[r[k] for k in ['bid_over_value_local','efficiency','welfare_eq_per_cell','welfare_fb_per_cell','regional_area_eq','regional_area_fb','eps_local_abs','eps_regional_abs','eps_worst_local_abs']]
        rows.append([r['kappa'],r['local_local'],*vals])
        out.append(fmt(*vals[:6],n=3))
    emit(4,'kappa local_pair_cost bid_ratio efficiency auction first_best regional_area regional_area_fb d_local d_regional max_local',rows,out)
    rows=[];out=[]
    for k in [1,8]:
        path=[record('eq_out/'+r['source']) for r in read('chain_selected.csv') if r['wdp']=='aware' and r['N']=='128' and float(r['kappa'])==k]
        path.sort(key=lambda x:x['alpha'])
        lg=next(x for x in record('local_game.json') if x['kappa']==k)
        for mode in ['path128','local_game']:
            bids=[];prob=[]
            for r in path:
                alpha=r['alpha']
                bid=(r if mode=='path128' else lg)['bid_over_value_local']
                pr=1-r['regional_winners_eq'] if mode=='path128' else min(1,lg['m_star']/alpha)
                rows.append([k,mode,alpha,bid,pr])
                bids.append(bid);prob.append(pr)
            out.append(fmt(*(bids if mode=='path128' else bids[:1]),*prob,n=3))
    emit(5,'kappa case alpha local_bid_ratio prob_locals_win',rows,out)
    vals={}
    for r in read('table6.csv'):
        key=int(r['g']),float(r['kappa'])
        vals.setdefault(key,{})[float(r['init'])]=max(float(r['eps_local_abs']),float(r['eps_regional_abs']))
    rows=[[*k,*(v[j] for j in [0,.5,1])] for k,v in sorted(vals.items())]
    emit(6,'g kappa init_zero init_half init_value',rows,[[*r[:2],*fmt(*r[2:])] for r in rows])
    rows=[];out=[]
    for key,p in sorted(pairs.items()):
        r=prof[key]
        delta=[p['confirm_welfare'],p['confirm_welfare_se']]
        gains=[r['worst_local'],r['worst_regional']]
        rows.append([*key,*delta,*gains])
        out.append([key[1],*fmt(*delta),*fmt(*gains,n=6)])
    emit(7,'run lambda delta_welfare se worst_local worst_regional',rows,out)
    w={r['job']:r['welfare_eq_per_cell'] for r in read('R2/jobs.csv')}
    pairs={r['a']:r for r in read('R2/paired.csv') if r['label']=='aware_blind'}
    rows=[];out=[]
    for m in ['W8','W12']:
        for k in [.5,1]:
            r=pairs[f'{m}_k{k}_old']
            vals=[w[r['a']],w[r['b']],r['w'],r['w_se']]
            rows.append([m,k,*vals]);out.append([k,*fmt(*vals)])
    emit('S1','map kappa aware blind difference se',rows,out)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=root/'derived/tables')
    output=ap.parse_args().out
    output.mkdir(parents=True,exist_ok=True)
    build()
