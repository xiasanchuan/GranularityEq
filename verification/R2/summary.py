from audit_r2 import *
scores={x['job']:x for x in read('jobs.csv')}
assert len(scores)==19 and sum(x['screen']=='REVIEW' for x in scores.values())==5
p={r['a']:r for r in read('paired.csv') if r['label']=='partition'}
out=[]
for mode in ['old','refit','blind']:
    for r in read('confirm_'+mode+'.csv'):
        n=r['job'];x=scores[n]
        r.update(which='local' if 'g2' in n else 'regional',lower=float(r['gain'])-1.96*float(r['se']),upper=float(r['gain'])+1.96*float(r['se']),screen=x['screen'])
        r.update(margin='',margin_se='',new_margin='',new_margin_se='')
        if n in p:
            d=np.load(H/(n+'.npy'))-np.load(H/('W12_g1_lam0_'+mode+'.npy'))
            r.update(margin=p[n]['w'],margin_se=p[n]['w_se'],new_margin=d.mean(),new_margin_se=d.std(ddof=1)/np.sqrt(len(d)))
        out.append(r)
save('confirmation.csv',out)
save('smooth.csv',[read('smooth'+lam+'.csv')[0] for lam in ['0.25','0.3','0.35']])
rows=[]
for n,x in scores.items():
    peak=max(float(x['worst_local']),float(x['worst_regional']))
    mean=max(float(x['gain_local']),float(x['gain_regional']))
    ext=next(y for y in read('extremes.csv') if y['job']==n and float(y['gain'])==peak)
    rows.append(dict(job=n,screen=x['screen'],welfare=x['welfare_eq_per_cell'],first_best=x['welfare_fb_per_cell'],class_gain=mean,max_gain=peak,over_local=sum(int(y['over']) for y in read('extremes.csv') if y['job']==n and y['group']=='local'),bidder=ext['bidder']))
save('diagnostics.csv',rows)
print('19 checks; max class',max(r['class_gain'] for r in rows))
for r in out:
    if 'g2_' in r['job']:print(r['job'],round(r['lower'],6),round(r['upper'],6))
