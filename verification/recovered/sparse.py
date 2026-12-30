from recover import *
import replay_new as rep
from positive import dp
import sys
part=int(sys.argv[1])
def padded(b,q):
    # Vacant locations submit zero and are never allowed to win.
    B=np.zeros((q['W']*q['N']+q['n_regional'],b.shape[1]))
    B[ix]=b
    t,c=dp(B,dict(q,n_local=q['W']*q['N']))
    return t[ix],c[ix]
rep.grid=padded;rep.D=R;rows=[]
todo=[r['source'] for r in read('inventory.csv') if r['source'].startswith('W8_rho/') and max(float(r[k]) for k in ['max_local','max_regional'])>.005]
assert len(todo)==22
for src in todo[part::3]:
    with np.load((R/src).with_suffix('.npz')) as a:
        ix=np.r_[a['loc_col']*8+a['loc_row'],256+np.arange(7)]
    x,_=rep.run(src,32768);rows.append(x);save(f'sparse{part}.csv',rows)
    print(src,x['local_mean'],x['regional_mean'],flush=True)
