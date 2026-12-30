from recover import *
import replay_new as rep
from positive import dp
rep.grid=dp;rep.D=R;rows=[]
for r in read('../jobs.csv'):
    if r['source'].startswith(('W8_rep/','W8_sel/','W8_lam/')) and 'g2_k0.5_s0_lam0.35' in r['source'] and r['init']=='1.0':
        x,_=rep.run(r['source'],32768);rows.append(x);save('control.csv',rows)
        print(x['source'],x['local_mean'],flush=True)
