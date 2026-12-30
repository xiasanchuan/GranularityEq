from recover import *
import replay_new as rep
import sys
mode=sys.argv[1]
rep.D=R
rows=[]
for x in read('../jobs.csv'):
    src=x['source']
    if mode=='w8' and not (src.startswith('W8') and x['wdp']=='blind'):continue
    if mode=='coarse' and not src.startswith('CHAIN/'):continue
    if mode=='init' and not (src.startswith(('W8_rep','W8_sel')) and x['wdp']=='aware' and x['passes_class_grid']=='True' and max(float(x[k]) for k in ['eps_local_abs_mc','eps_regional_abs_mc'])>.005):continue
    if mode=='init':
        from positive import dp
        rep.grid=dp
    r,_=rep.run(src,65536 if mode=='coarse' else 32768);rows.append(r);save(mode+'.csv',rows)
    print(r['source'],r['local_mean'],flush=True)
