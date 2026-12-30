"""Regenerate the analysis from saved outputs, leaving reference data untouched."""
import csv, math, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'derived'
def call(script,*args):
    subprocess.run([sys.executable,'-B',script,*args],check=True,cwd=ROOT)

def match(a,b):
    if a==b:return True
    try:return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-11)
    except ValueError:return False

def compare(ref,new):
    def read(f):
        with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.reader(stream))
    x,y=read(ref),read(new)
    if len(x)!=len(y):raise ValueError(f'Row count: {ref}')
    for n,(a,b) in enumerate(zip(x,y),1):
        if len(a)!=len(b) or not all(match(u,v) for u,v in zip(a,b)):
            raise ValueError(f'Mismatch: {ref}, row {n}')
    print('Matched',ref.relative_to(ROOT),len(x)-1,'rows')

def check_pairs():
    def rows(path):
        with path.open(encoding="utf-8-sig",newline="") as stream:
            return list(csv.DictReader(stream))
    pairs=rows(OUT/"data/paired_welfare.csv")
    for sample,table,field in [("evaluation","01","delta_auction"),("confirmation","07","delta_welfare")]:
        ref={(x["run"],x["lambda"]): x for x in rows(ROOT/f"tables/table_{table}.csv") if x["lambda"]}
        for x in pairs:
            if x["sample"] != sample:
                continue
            y=ref.pop((x["run"],x["lambda"]))
            if not (match(x["change"],y[field]) and match(x["paired_se"],y["se"])):
                raise ValueError(f"Table {table}: {x}")
        if ref:
            raise ValueError(f"Unmatched rows in Table {table}")
    print("Matched paired estimates and standard errors for Tables 1 and 7")

def main():
    if not __debug__:raise SystemExit('Run without -O')
    os.environ['PYTHONUTF8']='1'
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl'))
    call('analysis/export_data.py')
    check_pairs()
    call('analysis/welfare.py')
    call('analysis/make_tables.py')
    for name in ['runs.csv','paired_welfare.csv']:compare(ROOT/'catalog'/name,OUT/'data'/name)
    compare(ROOT/'analysis/welfare.csv',OUT/'welfare.csv')
    for f in sorted((ROOT/'tables').glob('table_*.csv')):compare(f,OUT/'tables'/f.name)
    call('analysis/make_figs.py','--data','results/eq_out','--local_game','results/local_game.json','--extras','--out','derived/figs')
    for n in ['fig1_schematic','fig2_chain','fig3_mechanism','fig4_w12_welfare','fig5_optimal_g_map','fig6_wedge']:
        for suffix,magic in [('.png',bytes.fromhex('89504e47')),('.pdf',b'%PDF')]:
            if not (OUT/'figs'/(n+suffix)).read_bytes().startswith(magic):raise ValueError(n)
    print('Finished. See derived/ for six figures, table CSVs, the run index and welfare calculations.')
if __name__=='__main__':main()
