from recover import *
jobs={x['source']:x for x in read('../jobs.csv')}
def key(j):return (j['wdp'],int(j['N']),float(j['kappa']),float(j['alpha']))
S={key(j):j for j in read('../chain_selected.csv')}
def gain(r):return max(float(r[k]) for k in ['local_mean','regional_mean','exit_gain'])
def lower(r):return max(float(r[k])-4*float(r[k+'_se' if k!='exit_gain' else 'exit_se']) for k in ['local_mean','regional_mean','exit_gain'])
a=collections.defaultdict(list)
for r in read('chain.csv')+read('coarse.csv'):a[key(jobs[r['source']])].append(r)
assert len(S)==len(a)==96 and sum(map(len,a.values()))==248
rows=[];bad=set()
for k in sorted(a):
    v=a[k];j=S[k];r=next(x for x in v if x['source']==j['source'])
    vs={x['source'].split('/')[0]:gain(x) for x in v}
    if min(lower(x) for x in v)>.01:bad.add(k)
    rows.append(dict(wdp=k[0],n=k[1],kappa=k[2],alpha=k[3],selected=j['source'],original_grid=max(float(j[z]) for z in ['eps_local_abs','eps_regional_abs']),selected_test=gain(r),local_peak=r['local_max'],fine=vs['CHAIN_fine'],avg=vs['CHAIN_avg'],coarse=vs.get('CHAIN',''),min_lower_4se=min(map(lower,v))))
save('chain_decisions.csv',rows)
print('chain issues',collections.Counter(k[0] for k in bad))
print('over cutoff',sum(x['selected_test']>.01 for x in rows))
zero=sorted(read('zero.csv')+sum([read(f'zero_part{i}.csv') for i in range(3)],[]),key=lambda x:x['source'])
assert len(zero)==46
z={r['source']:r for r in zero}
base='W12/g1_k0_s0.json'
def welfare(s):return np.load(HERE/(Path(s).stem+'.npy'))
pairs=[]
for lam in sorted(set(float(jobs[s]['lam']) for s in z)):
    idx=[base]+[s for s in z if s!=base and float(jobs[s]['lam'])==lam]
    assert len(idx)==6
    order=sorted(idx,key=lambda s:-float(z[s]['W']))
    d=welfare(order[0])-welfare(order[1])
    g2=next(s for s in idx if jobs[s]['g']=='2')
    diff=welfare(g2)-welfare(base)
    pairs.append(dict(lam=lam,best_g=jobs[order[0]]['g'],second_g=jobs[order[1]]['g'],gap=d.mean(),gap_se=d.std(ddof=1)/np.sqrt(len(d)),g2_minus_g1=diff.mean(),paired_se=diff.std(ddof=1)/np.sqrt(len(d)),old_g2_minus_g1=float(z[g2]['old_W'])-float(z[base]['old_W'])))
save('paired.csv',pairs)
print([(r['lam'],r['best_g'],round(r['g2_minus_g1'],6),round(r['paired_se'],6)) for r in pairs])