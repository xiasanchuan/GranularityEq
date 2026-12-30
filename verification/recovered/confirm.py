from replay_new import *
# Re-test the specific local bidder picked on the first holdout, on a third sample.
rows=[]
for row in read('zero.csv'):
    src=row['source']
    if not src.startswith('W12/g2_'):continue
    q=json.loads((R/src).read_text());j=int(row['local_index'])
    with np.load((D/src).with_suffix('.npz')) as f:beta=f['beta'];vm=f['vmax']
    br=fit(q,beta,vm,32768)[j]
    g=[]
    for u,b,t,c in draws(q,beta,vm,452631,131072):
        x=u[j];v=x*vm[j];a=np.minimum(v,vm[j]*br[(x*len(br)).astype(int)])
        g.append((2*((v-a)*(a>t[j])-(v-b[j])*(b[j]>t[j]))/vm[j]).mean())
    r=dict(source=src,index=j,original=row['local_max'],gain=np.mean(g),se=np.std(g,ddof=1)/np.sqrt(len(g)),n=131072)
    print(r,flush=True);rows.append(r);save('confirm.csv',rows)
