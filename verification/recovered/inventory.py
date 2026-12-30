from recover import *
rows=[]
for r in read('../jobs.csv'):
    src=r['source']
    json_path=R/src
    q=json.loads(json_path.read_text())
    p=(R if r['strategy']=='True' else D)/Path(src).with_suffix('.npz')
    with np.load(p,allow_pickle=False) as f:a=dict(f)
    m=q['n_local'];V=a['vmax'];n=len(V);b=a['beta']
    assert all(np.isfinite(x).all() for x in a.values())
    assert n==m+q['n_regional'] and b.shape[0]==n and b.ndim==2
    assert (b>=0).all()
    e=(a['U_br']-a['U_cur_grid'])*2/V
    err=abs((a['gross']-a['borne']).sum()/(q['W']*q['N'])-q['welfare_eq_per_cell'])
    rows.append(dict(source=src,location=p.relative_to(ROOT).as_posix(),sha256=sha(p.read_bytes()),local=m,regional=n-m,knots=b.shape[1],welfare_error=err,utility_error=np.abs(a['gross']-a['borne']-a['paid']-a['U_mc']).max(),max_local=e[:m].max(),max_regional=e[m:].max(),min_bid=b[:,1:].min(),min_step=np.diff(b,axis=1).min()))
assert len(rows)==len({r['source'] for r in rows})==873
save('inventory.csv',rows)
for k in ['welfare_error','utility_error','max_regional']:print(k,max(x[k] for x in rows))
print('peak regional outside class in W8',[(r['source'],r['max_regional']) for r in rows if r['source'].startswith(('W8_lam/','W8_alpha/','W8_rho/')) and 'blind' not in r['source'] and r['max_regional']>.005][:15])
