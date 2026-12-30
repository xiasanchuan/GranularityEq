"""Check the archive and rebuild the numerical summaries used in the paper."""
import argparse,csv,hashlib,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V=ROOT/'verification'
def lines(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run(name,*args):
    print('\nRunning',name,flush=True)
    subprocess.run([sys.executable,'-B',str(ROOT/name),*args],check=True,cwd=ROOT)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--figures',action='store_true',help='Also rebuild the plots in derived/figs')
    ap.add_argument('--hashes',action='store_true',help='Check immutable inputs and code against SHA256SUMS before running')
    args=ap.parse_args()
    if not __debug__:raise SystemExit('Run Python without -O so that numerical checks are enabled.')
    if args.hashes:
        checks=(ROOT/'SHA256SUMS').read_text('utf8').splitlines()
        for line in checks:
            expected,name=line.split('  ',1)
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:raise ValueError(name)
        print('Input files verified',len(checks))
    data=ROOT/'results/eq_out'
    jobs={p.with_suffix('.npz') for p in data.rglob('g*.json')}
    if len(jobs)!=873 or jobs!=set(data.rglob('*.npz')):raise ValueError('Expected 873 JSON and NPZ pairs. Check the results/eq_out directory.')
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['PYTHONUTF8']='1'
    for name in ['audit','recovered/inventory','recovered/summarize','R2/audit_r2','R2/summary','R2/compare_profiles','R3/audit','R3/tables','R3/check_theory','R3/check_bounds']:
        run('verification/'+name+'.py')
    assert len(lines(V/'jobs.csv'))==873 and len(lines(V/'R2/jobs.csv'))==19 and len(lines(V/'R3/profiles.csv'))==8
    for row in lines(V/'recovered/inventory.csv'):
        assert max(float(row[key]) for key in ('welfare_error','utility_error'))<1e-9,row['source']
    run('analysis/welfare.py')
    run('analysis/make_tables.py')
    if args.figures:
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'derived/mpl'))
        run('analysis/make_figs.py','--extras','--data','results/eq_out','--local_game','results/local_game.json','--out','derived/figs')
        for n in ('fig1_schematic','fig2_chain','fig3_mechanism','fig4_w12_welfare','fig5_optimal_g_map','fig6_wedge'):
            assert (ROOT/'derived/figs'/(n+'.pdf')).read_bytes().startswith(b'%PDF')
    print('\nVerified 873 baseline schedules, 19 R2 jobs and 8 R3 jobs.')
if __name__=='__main__':main()
