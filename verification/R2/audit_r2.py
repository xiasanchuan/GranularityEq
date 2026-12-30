from pathlib import Path
import tarfile,hashlib,json,io,csv,collections
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[1];P=ROOT/'code/Granularity_GPU_R2'
plan=json.loads((P/'plan.json').read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
def save(name,rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (H/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(a,b):np.testing.assert_allclose(a,b,atol=5e-11,rtol=1e-11)
def load(role):
    p=ROOT/'data/Granularity_R2_results'/('Granularity_R2_'+role+'_main.tar.gz')
    with tarfile.open(p,'r:gz') as t:
        data={}
        for x in t:
            assert x.isfile() and x.name not in data and x.size<16*1024*1024
            data[x.name]=t.extractfile(x).read()
    pre=role+'/main/'
    assert pre+'SUCCESS' in data and not any('failed.txt' in x for x in data)
    for x in data:
        if x.startswith('code/'):assert data[x]==(P/x[5:]).read_bytes()
        if x.startswith(pre+'check_'): assert b'ALL CHECKS PASSED' in data[x]
    tasks=json.loads(data[pre+'jobs.json']);assert set(tasks)=={n for n in plan if plan[n]['role']==role}
    assert {x.split('/')[-2] for x in data if x.endswith('/result.json')}==set(tasks)
    code='-'.join(sha((P/k).read_bytes())[:12] for k in ['solver.py','ge_model.py','experiment.py','run.py'])
    for n,t in tasks.items():
        item=plan[n];f=pre+n+'/'
        r=json.loads(data[f+'result.json']);c=r['config']
        assert c==json.loads(data[f+'config.json'])==dict(item['c'],code=code,legacy_hash=item['digest'])
        assert t['c']==item['c'] and r['seed_held_out']==[34,0] and r['seed_fitting']==[23,0]
        assert r['n_eval']==131072 and r['ticks_per_unit']==10000000
        b=data[f+'strategies.npz'];assert r['sha256']==sha(b)
        with np.load(io.BytesIO(b),allow_pickle=False) as z:a=dict(z)
        if item['old']:
            old=P/item['old'];assert sha(old.read_bytes())==item['digest']
            with np.load(old) as z:
                for k in ['beta','vmax','loc_row','loc_col','reg_start']:assert np.array_equal(z[k],a[k])
            assert not r['history']
        else:assert len(r['history'])==100 and [x['iteration'] for x in r['history']]==list(range(1,101))
        yield n,r,a
def collect():
    rows=[];checks=[];pairs=[];samples={};flag=[];packs=[]
    for role in ['core','audit','blind']:
        p=ROOT/'data/Granularity_R2_results'/('Granularity_R2_'+role+'_main.tar.gz')
        packs.append(dict(file=p.name,sha256=sha(p.read_bytes()),bytes=p.stat().st_size))
        for n,r,a in load(role):
            c=r['config'];m=len(a['loc_col']);v=a['vmax'];N=len(v);K=c['k'];g=c['g'];W=12 if m==864 else 8;A=288 if W==12 else 64
            assert np.array_equal(a['loc_col']*W+a['loc_row'],np.arange(m))
            close(v[:m],1+c['lam']*(g*g-1));close(v[m:],A)
            assert all(np.isfinite(x).all() for x in a.values() if x.dtype.kind in 'fiu')
            for k in ['beta','strategy_grid400','strategy_grid2000','strategy_fine']:
                b=a[k];assert (b>=0).all() and np.diff(b,axis=1).min()>=-1e-12 and (b-v[:,None]*np.linspace(0,1,b.shape[1])).max()<1e-6
            s=a['samples'];samples[n]=s;assert s.shape==(131072,5)
            assert list(a['columns'])==['welfare','first_best','revenue','edges','regionals']
            assert (s[:,0]-s[:,1]).max()<3e-7 and np.all(s[:,2:]>=0)
            close(s[:,3:],s[:,3:].round())
            for j,k in enumerate(['welfare_eq_per_cell','welfare_fb_per_cell','revenue_per_cell','edges','regional_winners_eq']):
                close(s[:,j].mean(),r[k]);close(s[:,j].std(ddof=1)/np.sqrt(len(s)),r[k+'_se'])
            close(a['paid'].sum()/m,r['revenue_per_cell']);close(a['borne'].sum()/m,r['interference_per_cell'])
            close(a['borne'].sum(),s[:,3].mean()*K/4)
            close((a['U_mc']+a['paid']).sum()/m,r['welfare_eq_per_cell'])
            close(a['win_eq'][m:].sum(),r['regional_winners_eq'])
            close((a['win_eq'][:m].sum()*g*g+a['win_eq'][m:].sum()*A)/m,r['area_sold_eq'])
            close(2*(a['mean_bid'][:m]/v[:m]).mean(),r['bid_over_value_local'])
            close(s[:,0].mean()/s[:,1].mean(),r['efficiency'])
            assert list(a['deviations'])==['grid400','grid2000','fine','exit']
            for label,start,end in [('local',0,m),('regional',m,N)]:
                y=a['gains'][:,start:end];se=a['gain_se'][:,start:end]
                close(max(y.max(),0),r['worst_'+label]);close(max(y.mean(1).max(),0),r['gain_'+label])
                for j,name in enumerate(a['deviations']):
                    d=r['deviations'][label][name];i=d['worst_id']-start
                    close(d['mean'],y[j].mean());close(d['worst'],y[j].max());close(y[j,i],d['worst']);close(se[j,i],d['worst_se'])
                    checks.append(dict(job=n,group=label,action=name,**d))
                j,i=np.unravel_index(y.argmax(),y.shape)
                flag.append(dict(job=n,group=label,action=a['deviations'][j],bidder=i+start,gain=y[j,i],se=se[j,i],over=int((y.max(0)>.005).sum()),over_4se=int(((y-4*se).max(0)>.005).sum())))
            assert (a['gains'].max()>.005)==(r['screen']=='REVIEW')
            rows.append(dict(job=n,role=role,**{k:r[k] for k in ['screen','welfare_eq_per_cell','welfare_fb_per_cell','efficiency','revenue_per_cell','interference_per_cell','area_sold_eq','bid_over_value_local','gain_local','gain_regional','worst_local','worst_regional','seconds','sha256']},regional_area=r['regional_winners_eq']*A/m,avg_last10_change=np.mean([q['mean_change'] for q in r['history'][-10:]]) if r['history'] else ''))
    assert len(rows)==19
    def diff(label,n1,n2):
        x=samples[n1]-samples[n2];o=dict(label=label,a=n1,b=n2)
        for j,k in enumerate(['w','fb','rev','edges','regions']):
            d=x[:,j];o[k]=d.mean();o[k+'_se']=d.std(ddof=1)/len(d)**.5
        if not label.startswith('partition'):assert np.abs(x[:,1]).max()<1e-14
        pairs.append(o)
    for n in samples:
        if n.startswith('W12_g2_'):diff('partition',n,'W12_g1_lam0_'+n.split('_')[-1])
        if n.endswith('_refit') and 'blind' not in n:diff('refit_old',n,n.replace('refit','old'))
        if 'blind' in n:diff('aware_blind',n.replace('blind_refit','old'),n)
    for k in ['0.25','0.3','0.35']:
        d=(samples['W12_g2_lam'+k+'_refit']-samples['W12_g1_lam0_refit']-samples['W12_g2_lam'+k+'_old']+samples['W12_g1_lam0_old'])[:,0]
        print('difference in gaps',k,d.mean(),d.std(ddof=1)/len(d)**.5)
    save('jobs.csv',rows);save('paired.csv',pairs);save('extremes.csv',flag);save('deviations.csv',checks);save('packages.csv',packs)
    for x in pairs:print(x['a'],x['label'],*[round(x[k],7) for k in ['w','w_se','fb','fb_se','rev']])
if __name__=='__main__':collect()
