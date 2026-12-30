"""Reconstruct the welfare accounting in Sections III and VI of the paper."""
from pathlib import Path
import csv
import json
from math import isclose
import argparse

root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/'verification/R3'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def compare(design,k,lam,g,single,group):
    def welfare(pair):
        return float(pair['welfare_fb_per_cell']),float(pair['welfare_eq_per_cell'])
    f0,w0=welfare(single)
    f1,w1=welfare(group)
    saving=(f0-w0)-(f1-w1)
    cost=f0-f1
    assert isclose(saving-cost,w1-w0,abs_tol=1e-12)
    return dict(design=design,kappa=k,lam=lam,g=g,cells=g*g,loss_single=f0-w0,
                loss_group=f1-w1,shortfall_reduction=saving,first_best_cost=cost,
                delta_welfare=w1-w0)

def main(out):
    rows=[]
    r={x['job']:x for x in read('profiles.csv')}
    decomposition={x['job']:x for x in read('mechanism.csv')}
    for a in read('pairs.csv'):
        j=int(a['seed'])
        lam=float(a['lam'])
        tag=f'W12_s{j}_g2_lam{lam}'
        d=compare(f'paired_run_{j}',0,lam,2,r[f'W12_s{j}_g1_lam0'],r[tag])
        m=decomposition[tag]
        assert isclose(d['shortfall_reduction'],-float(m['delta_first_best_loss']),abs_tol=1e-11)
        assert isclose(d['delta_welfare'],float(a['welfare']),abs_tol=1e-11)
        assert isclose(d['delta_welfare'],float(m['delta_local_value'])+float(m['delta_regional_value']),abs_tol=1e-11)
        rows.append(d)
    data=json.loads((root/'results/eq_out/W12/table.json').read_text('utf8'))
    for k in (0,.25,.5,1):
        subset=[x for x in data if x['kappa']==k and x['wdp']=='aware' and x['local_local'] and not x.get('reserve_kappa',0)]
        base,=[x for x in subset if x['g']==1]
        for x in subset:
            if x['g']>1:
                rows.append(compare('baseline',k,x['lam'],x['g'],base,x))
    rows.sort(key=lambda d:(d['design'],d['kappa'],d['lam'],d['g']))
    assert len(rows)==186
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('W12 welfare comparisons',len(rows))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=root/'derived/welfare.csv')
    main(ap.parse_args().out)
