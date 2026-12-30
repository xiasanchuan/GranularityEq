"""Archive and accounting checks. Run with Python 3.13 and NumPy 2.2.4."""
from pathlib import Path
import csv,io,json,tarfile,hashlib,sys,itertools,time
import numpy as np
H=Path(__file__).resolve().parent
ROOT=H.parents[1]
PUB=ROOT/'code/Granularity_GPU_R3'
FILE=ROOT/'data/Granularity_R3_results/Granularity_R3_all.tar.gz'
T=10000000
M=864
N=131072
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
    with (H/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):
    with (H/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def eq(a,b,tol=2e-11):np.testing.assert_allclose(a,b,atol=tol,rtol=0)
def archive():
    files={}
    with tarfile.open(FILE,'r:gz') as t:
        for x in t:
            if x.isdir():continue
            assert x.isfile() and x.size<15000000 and x.name not in files
            files[x.name]=t.extractfile(x).read()
    return files
def records(files):
    for key,item in json.loads(files['code/plan.json']).items():
        path=item['role']+'/main/'+key+'/'
        q=json.loads(files[path+'result.json'])
        with np.load(io.BytesIO(files[path+'strategies.npz']),allow_pickle=False) as z:a=dict(z)
        yield key,q,a
def paired(x,y):
    d=x-y
    return d.mean(),d.std(ddof=1)/np.sqrt(len(d))
def verify():
    f=archive();print(sha(FILE.read_bytes()))
    plan=json.loads(f['code/plan.json'])
    assert len(plan)==8 and {(p['c']['g'],p['c']['lam'],p['c']['seed']) for p in plan.values()}=={(g,l,z) for z in [1,2] for g,l in [(1,0),(2,.25),(2,.3),(2,.35)]}
    for x in f:
        if x.startswith('code/'):assert (PUB/x[5:]).read_bytes()==f[x],x
        assert not x.endswith('failed.txt')
    for line in f['code/SHA256SUMS'].decode().splitlines():
        digest,fn=line.split('  ',1);assert digest==sha(f['code/'+fn])
    version='-'.join(sha(f['code/'+k])[:12] for k in ('solver.py','ge_model.py','experiment.py','learning.py','run.py','check.py','report.py','plan.json'))
    for role,ngpu in [('pu1',4),('pu3',2)]:
        d=role+'/main/'
        ok=json.loads(f[d+'SUCCESS'])
        assert ok['code']==version and set(ok['jobs'])=={k for k,p in plan.items() if p['role']==role}
        assert set(ok['jobs'])==set(json.loads(f[d+'jobs.json']))
        tests=[x for x in f if x.startswith(d+'check_')]
        assert len(tests)==ngpu and all(b'ALL CHECKS PASSED' in f[x] for x in tests)
    def tab(n):return list(csv.DictReader(io.StringIO(f[n].decode('utf-8-sig'))))
    sm={r['job']:r for r in tab('summary.csv')};assert sm.keys()==plan.keys()
    data={};ranks=[];ind=[];rows=[];picks=[];trace=[]
    for key,r,a in records(f):
        c=r['config'];seed=c['seed'];g=c['g'];lam=c['lam'];prefix=plan[key]['role']+'/main/'+key+'/'
        assert c==json.loads(f[prefix+'config.json'])==dict(plan[key]['c'],code=version,legacy_hash=None)
        assert sha(f[prefix+'strategies.npz'])==r['sha256']==sm[key]['sha256']
        assert [u['iteration'] for u in r['history']]==list(range(1,101))
        assert r['seed_fitting']==[23,3] and r['seed_held_out']==[34,3] and r['seed_confirm']==[45,3]
        assert r['n_eval']==r['n_confirm']==N and c['samples']==c['fit']==65536
        assert r['ticks_per_unit']==T
        assert all(np.isfinite(x).all() for x in a.values() if x.dtype.kind in 'fiu')
        v=a['vmax'];eq(v[:M],1+3*lam);eq(v[M:],288)
        assert np.array_equal(a['loc_col']*12+a['loc_row'],np.arange(M))
        assert np.array_equal(a['reg_start'],np.arange(5)*12)
        x=a['samples'];z=a['confirmation'];assert x.shape==(N,5) and z.shape==(N,3)
        data[seed,lam]=(x,z)
        assert list(a['columns'])==['welfare','first_best','revenue','edges','regionals']
        assert list(a['confirmation_columns'])==['welfare','local_gain','regional_gain']
        assert (x[:,0]-x[:,1]).max()<3e-7 and x.min()>=0 and x[:,4].max()<=3
        eq(x[:,3:],x[:,3:].round())
        for j,k in enumerate(['welfare_eq_per_cell','welfare_fb_per_cell','revenue_per_cell','edges','regional_winners_eq']):
            eq(x[:,j].mean(),r[k]);eq(x[:,j].std(ddof=1)/np.sqrt(N),r[k+'_se'])
        eq(r['efficiency'],x[:,0].mean()/x[:,1].mean())
        eq(a['borne'],0);eq((a['paid']+a['U_mc']).sum()/M,x[:,0].mean());eq(a['paid'].sum()/M,x[:,2].mean())
        eq(a['win_eq'][M:].sum(),x[:,4].mean());eq((a['win_eq'][:M].sum()*g*g+a['win_eq'][M:].sum()*288)/M,r['area_sold_eq'])
        eq(2*(a['mean_bid'][:M]/v[:M]).mean(),r['bid_over_value_local'])
        for k in a:
            if k.startswith('strategy_') or k=='beta':
                b=a[k];assert b.shape==(869,129) and b.min()>=0 and np.diff(b,axis=1).min()>=-1e-12
                assert (b-v[:,None]*np.linspace(0,1,129)).max()<1.1e-7
        beta=a['beta'][:M]/v[0];dev=np.abs(beta-.75*np.arange(129)/128)
        if g==2:
            eq(beta,beta[::144].repeat(144,axis=0));assert np.diff(beta,axis=1).min()>0
            assert dev.max()>1e-6 and dev.min()>=0
        assert list(a['deviations'])==['grid400','grid2000','fine']+(['pooled','linear75'] if g==2 else [])+['exit']
        for j,(name,lo,hi) in enumerate([('local',0,M),('regional',M,869)]):
            Y=a['gains'][:,lo:hi];S=a['gain_se'][:,lo:hi]
            eq(max(0.,Y.max()),r['worst_'+name]);eq(max(0.,Y.mean(1).max()),r['gain_'+name])
            assert int((Y.max(0)>.005).sum())==r['over_'+name]
            for h,act in enumerate(a['deviations']):
                d=r['deviations'][name][act];i=d['worst_id']-lo
                eq(d['worst'],Y[h].max());eq(d['worst'],Y[h,i]);eq(d['worst_se'],S[h,i]);eq(d['mean'],Y[h].mean())
                ind.append(dict(job=key,group=name,action=act,**d))
            d=r['confirmation'][name];i=d['bidder'];act=d['action']
            eq(a['gains'][list(a['deviations']).index(act),i],Y.max())
            eq(d['gain'],z[:,1+j].mean());eq(d['se'],z[:,1+j].std(ddof=1)/np.sqrt(N))
            picks.append(dict(job=key,group=name,original=Y.max(),**d,lo95=d['gain']-1.96*d['se'],hi95=d['gain']+1.96*d['se']))
        assert (r['screen']=='REVIEW')==(a['gains'].max()>.005)
        for k in sm[key]:
            if k in r and isinstance(r[k],(float,int)):eq(float(sm[key][k]),r[k])
            if k in c and isinstance(c[k],(float,int)):eq(float(sm[key][k]),c[k])
        for t in r['history']:trace.append(dict(job=key,**t))
        rows.append(dict(job=key,seed=seed,g=g,lam=lam,**{k:r[k] for k in ['welfare_eq_per_cell','welfare_fb_per_cell','revenue_per_cell','efficiency','area_sold_eq','bid_over_value_local','gain_local','gain_regional','worst_local','worst_regional','over_local','over_regional','screen','seconds','sha256']},regional_area=x[:,4].mean()/3,confirm_welfare=z[:,0].mean(),max_distance_075=dev.max(),last10_local=np.mean([t['local_change'] for t in r['history'][-10:]]),last10_regional=np.mean([t['regional_change'] for t in r['history'][-10:]])))
    assert len(tab('paired.csv'))==6
    for rec in tab('paired.csv'):
        seed=int(rec['seed']);lam=float(rec['lam']);x,z=data[seed,lam];b,y=data[seed,0]
        eq(x[:,1],data[1,lam][0][:,1]);eq(b[:,1],data[1,0][0][:,1])
        row=dict(seed=seed,lam=lam)
        for lab,u,v in [('welfare',x[:,0],b[:,0]),('first_best',x[:,1],b[:,1]),('revenue',x[:,2],b[:,2]),('confirm_welfare',z[:,0],y[:,0])]:
            mu,se=paired(u,v);eq(float(rec[lab]),mu);eq(float(rec[lab+'_paired_se']),se)
            row.update({lab:mu,lab+'_se':se,lab+'_lo95':mu-1.96*se,lab+'_hi95':mu+1.96*se})
        ranks.append(row)
    save('profiles.csv',rows);save('pairs.csv',ranks);save('picks.csv',picks);save('deviations.csv',ind);save('history.csv',trace)
    print('matched',len(rows),len(ind))
    cross=[]
    for seed in [1,2]:
        for phase,j in [('evaluation',0),('confirmation',1)]:
            b=data[seed,0][j][:,0];x=data[seed,.25][j][:,0]-b;y=data[seed,.3][j][:,0]-b
            m=x.mean();n=y.mean();l=.25-.05*m/(n-m)
            delta=.05*(m*y-n*x)/(n-m)**2
            cross.append(dict(seed=seed,phase=phase,root=l,se=delta.std(ddof=1)/np.sqrt(N)))
    save('crossings.csv',cross)
    print(cross)
    for lam in [0,.25,.3,.35]:
        print(lam,'seed2-1',paired(data[2,lam][0][:,0],data[1,lam][0][:,0]))
if __name__=='__main__':verify()
