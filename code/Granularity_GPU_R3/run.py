#!/usr/bin/env python3
"""Server launcher. Run from the unpacked directory. No old output is overwritten."""
import argparse,os,sys,time,json,subprocess,hashlib,socket,threading,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ROLES={'pu1':4,'pu3':2}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    q=p.with_suffix('.json.tmp')
    q.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8')
    os.replace(q,p)

def manifest(a):
    plan=json.loads((ROOT/'plan.json').read_text(encoding='utf8'))
    tasks={}
    for k,z in plan.items():
        if z['role']!=a.role:continue
        c=z['c']
        if a.mode=='smoke':
            c=dict(c,samples=64,fit=128,eval=256,confirm=256,iters=2,batch=64,bins=100)
        tasks[k]=dict(c=c,old=None)
    if len(tasks)!={'pu1':6,'pu3':2}[a.role]:raise ValueError('invalid R3 plan')
    return tasks

def folder(a):
    return Path(a.out).resolve()/a.role/a.mode

def finished(path,verify=False):
    p=path/'result.json'
    q=path/'strategies.npz'
    if not (p.is_file() and q.is_file()):return False
    if not verify:return True
    return digest(q)==json.loads(p.read_text(encoding='utf8'))['sha256']

def status(a):
    from report import review
    return review(Path(a.out).resolve(),a.mode,a.cmd=='pack',a.role)

def child(a):
    import torch
    from experiment import experiment
    torch.set_num_threads(1)
    if a.device.startswith('cuda'):torch.cuda.set_device(torch.device(a.device))
    item=json.loads((folder(a)/'jobs.json').read_text(encoding='utf8'))[a.job]
    cfg=item['c']
    path=folder(a)/a.job
    legacy=item['old']
    # Restart from the latest complete checkpoint after an allocation failure.
    # RNG is seeded by iteration, and the batch cap is outside the scientific config.
    for retry in range(13):
        try:
            experiment(cfg,path,a.device,legacy)
            return
        except RuntimeError as ex:
            if 'out of memory' not in str(ex).lower() or retry==12:raise
            print('CUDA memory retry',retry+1,flush=True)
        import gc
        gc.collect()
        if a.device.startswith('cuda'):torch.cuda.empty_cache()
        os.environ['GE_RETRY']=str(retry+1)

def lock_directory(d):
    # A per-host advisory lock is released even on SIGKILL. Roles are disjoint.
    f=(d/'pool.lock').open('a+b')
    try:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit('Already running in '+str(d))
    return f

def pool(a):
    import torch,scipy
    from experiment import code_id
    d=folder(a)
    d.mkdir(exist_ok=True,parents=True)
    guard=lock_directory(d)
    devices=a.devices.split(',') if a.devices else ['cuda:'+str(i) for i in range(ROLES[a.role])]
    if a.mode=='smoke' and not a.devices:devices=devices[:1]
    if len(set(devices))!=len(devices):raise ValueError('duplicate devices')
    for v in devices:
        if v=='cpu' and a.mode!='smoke':raise ValueError('use a CUDA device for the full run')
        if v!='cpu':
            if not v.startswith('cuda:'):raise ValueError('expected cuda:0,cuda:1,...')
            print(v,torch.cuda.get_device_name(torch.device(v)),flush=True)
    print(time.ctime(),socket.gethostname(),torch.__version__,scipy.__version__,code_id(),flush=True)
    tasks=manifest(a)
    jobfile=d/'jobs.json'
    if jobfile.exists():
        old=json.loads(jobfile.read_text(encoding='utf8'))
        if old!=tasks:raise ValueError('job list or old path changed. Restore it or specify a new --out')
    else:dump(jobfile,tasks)
    ver=d/'version.txt'
    if ver.exists() and ver.read_text()!=code_id():raise ValueError('code changed. Choose a new --out')
    ver.write_text(code_id(),encoding='ascii')
    if (d/'SUCCESS').exists() and all(finished(d/k,True) for k in tasks):
        status(a)
        return
    (d/'SUCCESS').unlink(missing_ok=True)
    import queue
    todo=queue.Queue()
    for k,item in tasks.items():
        sub=d/k
        if (sub/'config.json').exists() and json.loads((sub/'config.json').read_text())['code']!=code_id():
            raise ValueError('job code mismatch. Choose new --out')
        if not finished(sub,True):
            if (sub/'result.json').exists():raise ValueError('incomplete/corrupt saved data '+k+', choose fresh --out')
            todo.put(k)
        elif item['old'] and digest(Path(item['old']))!=json.loads((sub/'result.json').read_text())['config']['legacy_hash']:
            raise ValueError('legacy strategy changed. Use fresh --out')
    errors=[]
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUNBUFFERED="1")
    def launch(cmd,log):
        # Children inherit the role lock on Linux: even a killed parent cannot
        # leave duplicate workers writing the same checkpoint on restart.
        kw={'pass_fds':(guard.fileno(),)} if os.name!='nt' else {}
        return subprocess.run([sys.executable,'-B','-u']+cmd,cwd=ROOT,env=env,
                                stdout=log,stderr=subprocess.STDOUT,**kw).returncode
    def work(device):
        try:
            with (d/('check_'+device.replace(':','_')+'.log')).open('w',encoding='utf8') as f:
                if launch(['check.py','--device',device],f):
                    raise RuntimeError('device check failed '+device)
            print(device,'CHECK PASSED',flush=True)
            while True:
                try:key=todo.get_nowait()
                except queue.Empty:return
                sub=d/key
                sub.mkdir(exist_ok=True)
                (sub/'failed.txt').unlink(missing_ok=True)
                print(time.ctime(),device,'START',key,flush=True)
                cmd=['run.py','worker',a.role,'--mode',a.mode,'--out',str(d.parents[1]),'--job',key,'--device',device]
                with (sub/'job.log').open('a',encoding='utf8') as f:
                    rc=launch(cmd,f)
                if rc or not finished(sub,True):
                    errors.append(key)
                    (sub/'failed.txt').write_text(str(rc))
                    print(device,'FAILED',key,flush=True)
                else:print(time.ctime(),device,'DONE',key,flush=True)
        except BaseException:
            errors.append(device)
            traceback.print_exc()
    threads=[threading.Thread(target=work,args=(v,)) for v in devices]
    for th in threads:th.start()
    for th in threads:th.join()
    if errors or not todo.empty():raise SystemExit('FAILED '+repr(errors))
    dump(d/'SUCCESS',dict(code=code_id(),jobs=list(tasks),finished=time.ctime()))
    status(a)
    if a.mode=='smoke':print('SMOKE PASSED (tiny sample, not scientific results)')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['start','pool','smoke','status','pack','list','worker'])
    p.add_argument('role',nargs='?',choices=ROLES)
    p.add_argument('--out',default=str(ROOT/'results'))
    p.add_argument('--mode',choices=('main','smoke'),default='main')
    p.add_argument('--devices')
    p.add_argument('--device')
    p.add_argument('--job')
    a=p.parse_args()
    if a.cmd=='pack' and a.role:p.error('pack combines both roles. Omit the machine argument.')
    if a.cmd not in ('pack','status') and not a.role:p.error('specify pu1 or pu3')
    if a.cmd=='smoke':a.mode='smoke'
    if a.cmd=='worker':child(a)
    elif a.cmd=='list':
        t=manifest(a)
        for k,v in t.items():print(k,v['old'] or 'train')
        print(len(t),'jobs')
    elif a.cmd in ('status','pack'):status(a)
    elif a.cmd=='start':
        d=folder(a)
        d.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-B','-u',str(ROOT/'run.py'),'pool',a.role,'--out',str(d.parents[1]),
            '--mode',a.mode]
        if a.devices:cmd+=['--devices',a.devices]
        with (d/'pool.log').open('a',encoding='utf8') as log:
            proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                  start_new_session=True,cwd=ROOT)
        time.sleep(2)
        print('PID',proc.pid,'log',d/'pool.log')
        if proc.poll() not in (0,None):raise SystemExit('Start failed, check pool.log')
    else:pool(a)
if __name__=='__main__':main()
