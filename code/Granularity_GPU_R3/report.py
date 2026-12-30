"""Shared-filesystem integrity checks and a single download for both hosts."""
from pathlib import Path
import csv,json,hashlib,tarfile,os,uuid
import numpy as np

ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def code_id():
    return '-'.join(digest(ROOT/f)[:12] for f in
                    ('solver.py','ge_model.py','experiment.py','learning.py','run.py','check.py','report.py','plan.json'))

def read(p):return json.loads(p.read_text(encoding='utf8'))
def require(ok,msg):
    if not ok:raise ValueError(msg)
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)

def review(out,mode,pack=False,role=None):
    from run import manifest
    from types import SimpleNamespace
    tasks={};arrays={};rows=[];paths=[]
    complete=True
    version=code_id()
    for machine in ([role] if role else ['pu1','pu3']):
        d=out/machine/mode
        expected=manifest(SimpleNamespace(mode=mode,role=machine))
        tasks.update(expected)
        if not (d/'jobs.json').exists():
            print(machine,'not started');complete=False;continue
        require(expected==read(d/'jobs.json'),str(d)+' jobs changed')
        done=d/'SUCCESS'
        if not done.is_file():complete=False
        else:
            marker=read(done)
            require(marker['code']==version and marker['jobs']==list(expected),machine+' version mismatch')
        paths.append(d)
        for key,task in expected.items():
            q=d/key;f=q/'result.json';p=q/'strategies.npz'
            if not f.exists() or not p.exists():
                complete=False
                last=(q/'job.log').read_text(encoding='utf8',errors='replace').splitlines() if (q/'job.log').is_file() else []
                print(machine,key,'FAILED' if (q/'failed.txt').exists() else 'pending/running',last[-1][:100] if last else '')
                continue
            r=read(f);c=task['c']
            require(r['config']==dict(c,code=version,legacy_hash=None)==read(q/'config.json'),key+' incorrect configuration')
            require(len(r['history'])==c['iters'] and r['n_eval']==c['eval'] and r['n_confirm']==c['confirm'],key+' incomplete')
            require(r['seed_fitting']==[23,3] and r['seed_held_out']==[34,3] and r['seed_confirm']==[45,3],key+' evaluation seeds')
            if pack:
                require(digest(p)==r['sha256'],key+' strategy hash')
                with np.load(p,allow_pickle=False) as z:
                    for name in z.files:
                        a=z[name]
                        if a.dtype.kind in 'fiu':require(np.isfinite(a).all(),key+' '+name+' non-finite')
                    y=z['samples'];extra=z['confirmation']
                    require(y.shape==(c['eval'],5) and extra.shape==(c['confirm'],3),key+' sample shape')
                    require(z['beta'].shape==(869,c['nv']) and (np.diff(z['beta'],axis=1)>=0).all(),key+' invalid strategy')
                    require((y[:,0]-y[:,1]).max()<3e-7,key+' welfare above first best')
                    np.testing.assert_allclose(y[:,:3].mean(0),[r['welfare_eq_per_cell'],r['welfare_fb_per_cell'],r['revenue_per_cell']],atol=1e-10,rtol=0)
                    np.testing.assert_allclose((z['U_mc']+z['paid']).sum()/864,y[:,0].mean(),atol=1e-10,rtol=0)
                    np.testing.assert_allclose(extra[:,1:].mean(0),[r['confirmation'][g]['gain'] for g in ('local','regional')],atol=1e-10,rtol=0)
                    arrays[c['seed'],c['lam']]=(y,extra[:,0])
            row=dict(job=key,role=machine,host=r['host'],seed=c['seed'],g=c['g'],lam=c['lam'],method=c['method'])
            for name in ['screen','welfare_eq_per_cell','welfare_fb_per_cell','revenue_per_cell','efficiency',
                         'bid_over_value_local','gain_local','gain_regional','worst_local','worst_regional',
                         'over_local','over_regional','seconds','sha256']:row[name]=r[name]
            for label in ('local','regional'):
                row.update({'confirm_'+label+'_'+k:v for k,v in r['confirmation'][label].items()})
            rows.append(row)
            print(machine,key,r['screen'],f"W={r['welfare_eq_per_cell']:.7f} max={max(r['worst_local'],r['worst_regional']):.6f}")
    complete=complete and len(rows)==len(tasks)
    print(mode,len(rows),'/',len(tasks),'COMPLETE' if complete else 'INCOMPLETE',flush=True)
    if not pack:return complete
    if not complete or len(rows)!=8:raise SystemExit('Wait for SUCCESS on both machines. Incomplete results were not packed.')
    paired=[]
    for seed in (1,2):
        b,bc=arrays[seed,0.]
        for lam in (.25,.3,.35):
            x,xc=arrays[seed,lam]
            np.testing.assert_allclose(x[:,1],arrays[1,lam][0][:,1],rtol=0,atol=1e-12)
            np.testing.assert_allclose(b[:,1],arrays[1,0.][0][:,1],rtol=0,atol=1e-12)
            row=dict(seed=seed,lam=lam)
            for name,diff in [('welfare',x[:,0]-b[:,0]),('first_best',x[:,1]-b[:,1]),
                              ('revenue',x[:,2]-b[:,2]),('confirm_welfare',xc-bc)]:
                row[name]=diff.mean();row[name+'_paired_se']=diff.std(ddof=1)/np.sqrt(len(diff))
            paired.append(row)
    name='Granularity_R3_all' if mode=='main' else 'Granularity_R3_SMOKE_ONLY'
    dest=out/(name+'.tar.gz')
    # Temporary files never overlap another pack operation on shared storage.
    import tempfile
    with tempfile.TemporaryDirectory(dir=out,prefix='pack_'+uuid.uuid4().hex) as stage:
        temp=Path(stage);write(temp/'summary.csv',rows);write(temp/'paired.csv',paired)
        with tarfile.open(temp/dest.name,'w:gz',compresslevel=2) as z:
            for d in paths:
                for f in sorted(d.rglob('*')):
                    if f.is_file() and f.name not in ('checkpoint.npz','pool.lock','pool.log') and not f.name.endswith('.tmp'):
                        z.add(f,arcname=f.relative_to(out).as_posix(),recursive=False)
            for f in sorted(ROOT.iterdir()):
                if f.is_file() and (f.suffix=='.py' or f.name in ('README.md','plan.json','requirements.txt','SHA256SUMS','LICENSE')):
                    z.add(f,arcname='code/'+f.name)
            z.add(ROOT/'fixtures',arcname='code/fixtures')
            for f in ['summary.csv','paired.csv']:z.add(temp/f,arcname=f)
        for f in ['summary.csv','paired.csv']:os.replace(temp/f,out/(name+'_'+f))
        os.replace(temp/dest.name,dest)
    print('RETURN',dest,'SHA256',digest(dest),flush=True)
    return True
