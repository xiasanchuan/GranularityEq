"""Independent double-precision check. Only NumPy and the saved W8 strategies are needed."""
from pathlib import Path
import numpy as np
import csv, json, itertools

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'results'/'eq_out'/'W8_mech'
W,N,L,H = 8,32,8,4
M = W*N
# Pick any disjoint set of regional intervals. Uncovered cells go to their
# sole local, since all the saved local strategies bid strictly positively a.s.
starts = np.arange(0,N-L+1,H)
region = (np.arange(N) >= starts[:,None]) & (np.arange(N) < starts[:,None]+L)
options = np.array(list(itertools.product([0,1],repeat=len(starts))))
options = options[(options@region <= 1).all(axis=1)]
covered = (options@region).astype(bool)
local = np.repeat(~covered,W,axis=1)
degree = np.full((N,W),4)
degree[[0,-1],:] -= 1
degree[:,[0,-1]] -= 1
edges = 2*M-N-W-(2*W*L-W-L)*options.sum(axis=1)
# Independent cell-level check of every possible assignment.
for mask, loc, tot in zip(options,local,edges):
    owner=np.arange(M).reshape(N,W)
    for i in np.flatnonzero(mask):
        owner[region[i]]=M+i
    assert np.array_equal(loc,owner.ravel()<M)
    assert sum(np.count_nonzero(np.diff(owner,axis=j)) for j in (0,1))==tot

def replay(k, batches=64, size=2048):
    src=DATA/f'g1_k{k:g}_s0_blind.npz'
    raw=json.loads(src.with_suffix('.json').read_text())
    with np.load(src) as a:
        beta=a['beta']
        vmax=a['vmax']
        assert np.array_equal(a['loc_col']*W+a['loc_row'],np.arange(M))
        assert np.array_equal(a['reg_start'],starts)
        assert np.all(beta[:M,1:]>0) and np.all(beta[:,0]==0)
        original_cost=a['borne'][:M].mean()
        implied_cost=(a['win_eq'][:M]*degree.ravel()*k/8).mean()
    cost=degree.ravel()*k/8
    gen=np.random.default_rng(848125)
    rows=[]
    gains=np.zeros(M)
    for _ in range(batches):
        u=gen.random((size,len(vmax)))
        v=u*vmax
        x=u*(beta.shape[1]-1)
        j=x.astype(np.int64)
        ix=np.arange(len(vmax))
        b=beta[ix,j]+(x-j)*(beta[ix,j+1]-beta[ix,j])
        # Regional net gain relative to selling to all locals, no physical cost in the objective.
        block=b[:,:M].reshape(size,N//H,H*W).sum(2)
        inc=b[:,M:]-block[:,:-1]-block[:,1:]
        score=np.stack([inc[:,mask.astype(bool)].sum(1) for mask in options],axis=1)
        choice=score.argmax(axis=1)
        assert np.all((score==score.max(axis=1,keepdims=True)).sum(1)==1)
        won=local[choice]
        gross=(v[:,:M]*won).sum(1)+(v[:,M:]*options[choice]).sum(1)
        total_cost=k/4*edges[choice]
        net=(v[:,:M]-b[:,:M]-cost)*won
        # Separate unilateral deviations. Each low type refuses participation,
        # all other types keep bidding. No simultaneous change of opponents.
        gain=-net*(v[:,:M]<cost)
        assert gain.min()>=0
        gains+=gain.sum(0)
        rows.append([2*b[:,:M].mean(),won.mean(),gross.mean()/M,total_cost.mean()/M,
                     (gross-total_cost).mean()/M,net.mean(),2*gain.mean()])
    avg=np.mean(rows,axis=0)
    se=np.std(rows,axis=0,ddof=1)/np.sqrt(batches)
    out=dict(kappa=k,profiles=size*batches,archive_welfare=raw['welfare_eq_per_cell'],
             archive_local_cost=original_cost,implied_local_cost=implied_cost,
             archive_grid_gap=raw['eps_local_abs'],archive_mc_gap=raw['eps_local_abs_mc'])
    for name,value,err in zip('bid_ratio local_win gross total_cost welfare utility_local exit_gain_normalized'.split(),avg,se):
        out[name]=value
        out[name+'_se']=err
    out['max_individual_exit_estimate']=np.max(2*gains/(size*batches))
    out['individual_estimates_over_005']=int(np.sum(2*gains/(size*batches)>.005))
    return out

if __name__=='__main__':
    result=[replay(k) for k in (.25,.5,1)]
    with (HERE/'replay.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    for r in result:
        print({n:round(float(v),8) for n,v in r.items()})
