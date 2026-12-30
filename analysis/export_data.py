"""Index all saved runs and export follow-up arrays without starting the solver."""
from pathlib import Path
import argparse,csv,tarfile,io,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def followups():
    for archive in sorted((ROOT/'data').glob('Granularity_*/*.tar.gz')):
        stage=archive.name.split('_')[1]
        with tarfile.open(archive,'r:gz') as tar:
            for m in tar:
                if m.isfile() and m.name.endswith('/strategies.npz'):
                    yield stage,archive,m.name,tar.extractfile(m).read()

def export(folder,arrays=False):
    folder.mkdir(parents=True,exist_ok=True)
    entries=[]
    base=ROOT/'results/eq_out'
    for path in sorted(base.rglob('g*.json')):
        npz=path.with_suffix('.npz')
        if not npz.is_file():raise FileNotFoundError(npz)
        entries.append(['baseline',path.relative_to(base).with_suffix('').as_posix(),
                        path.relative_to(ROOT).as_posix(),npz.relative_to(ROOT).as_posix(),'','',''])
    pairs={}
    for stage,path,key,blob in followups():
        job=key.split('/')[-2]
        with np.load(io.BytesIO(blob), allow_pickle=False) as a:
            x=a['samples']
            n=len(x)
            nc=len(a['confirmation']) if 'confirmation' in a else 0
            entries.append([stage,job,'verification/'+stage+('/jobs.csv' if stage=='R2' else '/profiles.csv'),
                            path.relative_to(ROOT).as_posix(),key,n,nc])
            if stage=='R3':
                pairs[job]=[x[:,0],a['confirmation'][:,0]]
            if arrays:
                dest=folder/stage/job
                dest.mkdir(parents=True,exist_ok=True)
                (dest/'strategies.npz').write_bytes(blob)
                for field,cols in [('samples','columns'),('confirmation','confirmation_columns')]:
                    if field in a:
                        np.savetxt(dest/(field+'.csv'),a[field],header=','.join(a[cols].astype(str)),
                                   delimiter=',',comments='',fmt='%.17g')
    with (folder/'runs.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['stage','job','record','arrays','archive_member','evaluation_rows','confirmation_rows'])
        w.writerows(entries)
    if len(set((s,k) for s,k,*_ in entries))!=900 or len(entries)!=900:
        raise ValueError('Expected 900 unique stage/job combinations')
    with (folder/'paired_welfare.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['run','lambda','sample','draws','change','paired_se'])
        for run in (1,2):
            for lam in ('0.25','0.3','0.35'):
                for j,sample in enumerate(('evaluation','confirmation')):
                    v=pairs[f'W12_s{run}_g2_lam{lam}'][j]-pairs[f'W12_s{run}_g1_lam0'][j]
                    w.writerow([run,lam,sample,len(v),v.mean(),v.std(ddof=1)/len(v)**.5])
    print('Indexed',len(entries),'jobs in',folder)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arrays',action='store_true',help='Also export 27 follow-up NPZ files and draw-level CSVs')
    ap.add_argument('--out',type=Path,default=ROOT/'derived/data')
    opt=ap.parse_args()
    export(opt.out,opt.arrays)
