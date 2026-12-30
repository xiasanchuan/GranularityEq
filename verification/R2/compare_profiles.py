"""Reconstruct the bidder-specific size contrasts and document the rule comparison."""
from audit_r2 import H, load, read, save, np, json
from pathlib import Path

def main():
    fits = {n:(r,a) for n,r,a in load('core') if n.endswith('_refit')}
    n0='W12_g1_lam0_refit'
    b0,x0=fits[n0]
    base=b0['config']
    assert len(fits)==4 and base['legacy_hash'] is None and base['g']==1 and base['k']==0
    matched=[]
    for lam in [.25,.3,.35]:
        n=f'W12_g2_lam{lam}_refit'
        r,a=fits[n]
        assert r['config']==dict(base,g=2,lam=lam)
        assert len(r['history'])==len(b0['history'])==100
        assert np.array_equal(a['columns'],x0['columns']) and a['columns'][0]=='welfare'
        x=a['samples'][:,0]-x0['samples'][:,0]
        y=np.load(H/(n+'.npy'),allow_pickle=False)-np.load(H/(n0+'.npy'),allow_pickle=False)
        assert x.size==y.size==base['eval']
        row=dict(lam=lam,seed=base['seed'],nv=base['nv'],bins=base['bins'],updates=base['iters'],draws=x.size)
        for tag,z in [('evaluation',x),('confirmation',y)]:
            row[tag]=z.mean()
            row[tag+'_se']=z.std(ddof=1)/np.sqrt(z.size)
        matched.append(row)
    save('size_contrasts.csv',matched)
    results=H.parents[1]/'results/eq_out'
    rules={n:(r,a) for role in ['audit','blind'] for n,r,a in load(role)}
    out=[]
    for m in ['W8','W12']:
        folder='W8_lam' if m=='W8' else m
        for k in [.5,1]:
            key=f'{m}_k{k}'
            ar,aa=rules[key+'_old']
            br,ba=rules[key+'_blind_refit']
            assert ar['config']['legacy_hash'] and not br['config']['legacy_hash']
            assert ar['seed_held_out']==br['seed_held_out']==[34,0]
            assert ar['config']['k']==br['config']['k']==k
            assert ar['config']['g']==br['config']['g']==1
            assert not ar['config']['blind'] and br['config']['blind']
            p=results/folder/f'g1_k{k}_s0.json'
            learn=json.loads(p.read_text('utf8'))['learn']
            with np.load(p.with_suffix('.npz'),allow_pickle=False) as old:
                assert np.array_equal(old['beta'],aa['beta'])
            assert aa['beta'].shape[1]==learn['nv']
            assert ba['beta'].shape[1]==br['config']['nv']
            np.testing.assert_allclose(aa['samples'][:,1],ba['samples'][:,1],rtol=0,atol=1e-11)
            x=aa['samples'][:,0]-ba['samples'][:,0]
            out.append(dict(map=m,kappa=k,aware_nv=learn['nv'],aware_bins=learn['nbins'],
                            blind_nv=br['config']['nv'],blind_bins=br['config']['bins'],
                            draws=x.size,difference=x.mean(),conditional_se=x.std(ddof=1)/np.sqrt(x.size)))
    save('rule_settings.csv',out)
    print('W12 size comparisons',len(matched),'Supplementary comparisons',len(out))
if __name__=='__main__':main()
