from audit import *
def main():
    profiles={};details=[];old_cases=[]
    for k,r,a in records(archive()):
        c=r['config'];seed=c['seed'];g=c['g'];lam=c['lam']
        u=a['U_mc']+a['paid'];x=a['samples'];z=a['confirmation']
        profiles[seed,lam]=(x,z)
        q=dict(job=k,seed=seed,lam=lam,g=g,local_value=u[:M].sum()/M,regional_value=u[M:].sum()/M,
               local_pay=a['paid'][:M].sum()/M,regional_pay=a['paid'][M:].sum()/M,
               regional_area=a['win_eq'][M:].sum()/3,local_area=a['win_eq'][:M].sum()*g*g/M,
               first_best_loss=(x[:,1]-x[:,0]).mean())
        if g==2:
            base=next(p for p in details if p['g']==1 and p['seed']==seed)
            for field in list(q)[4:]:q['delta_'+field]=q[field]-base[field]
            eq(q['delta_local_value']+q['delta_regional_value'],(x[:,0]-profiles[seed,0][0][:,0]).mean())
            i={.25:43,.30:821,.35:722}[lam]
            row=dict(job=k,bidder=i,max_r3=a['gains'][:,i].max(),fine_r3=a['gains'][2,i],fine_se=a['gain_se'][2,i])
            if (H/('tick_'+k+'.csv')).exists():row['new_search']=read('tick_'+k+'.csv')[i]['gain']
            old_cases.append(row)
        else:
            for key in list(q)[4:]:q['delta_'+key]=''
        details.append(q)
    save('mechanism.csv',details);save('prior_bidders.csv',old_cases)
    rows=[]
    for lam in [.25,.3,.35]:
        d=dict(lam=lam)
        for j,name in enumerate(['main','confirm']):
            b=profiles[2,0][j][:,0]-profiles[1,0][j][:,0]
            x=profiles[2,lam][j][:,0]-profiles[1,lam][j][:,0]
            for label,u in [('one',b),('four',x),('gap',x-b)]:
                d[name+'_'+label]=u.mean();d[name+'_'+label+'_se']=u.std(ddof=1)/N**.5
        rows.append(d)
    save('seed_differences.csv',rows)
    for x in details:print(x['job'],*[round(x[k],7) if x[k]!='' else '' for k in ('delta_local_value','delta_regional_value','delta_regional_area','delta_first_best_loss')])
    if len(list(H.glob('replay_W12*.csv')))==8:
        allr=[read(f'replay_{x["job"]}.csv')[0] for x in details]
        save('tick_summary.csv',allr)
        for k in ['max_error','local_max','regional_max']:print(k,max(float(x[k]) for x in allr))
        print('tested',sum(len(read('tick_'+x['job']+'.csv')) for x in allr))
if __name__=='__main__':main()
