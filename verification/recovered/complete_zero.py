from recover import *
import replay_new as rep
import sys
part=int(sys.argv[1]);rows=[]
todo=[r['source'] for r in read('archive.csv') if r['source'].startswith('W12/') and '_k0_' in r['source'] and r['source'] not in {x['source'] for x in read('zero.csv')}]
for src in todo[part::3]:
    row,w=rep.run(src,32768)
    np.save(HERE/(Path(src).stem+'.npy'),w)
    rows.append(row);save(f'zero_part{part}.csv',rows)
    print(src,flush=True)
