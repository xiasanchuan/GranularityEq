"""Build a static, offline results page using Python's standard library."""
from pathlib import Path
from html import escape as esc
import csv
ROOT=Path(__file__).resolve().parents[1]

def rows(file):
    with (ROOT/file).open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))
def pretty(s):
    if not s:return '—'
    try:return f'{float(s):.6g}'
    except ValueError:return esc(s)
def table(file):
    head,*data=rows(file)
    cols=''.join('<th>'+esc(x.replace('_',' '))+'</th>' for x in head)
    body=''.join('<tr>'+''.join('<td>'+pretty(v)+'</td>' for v in line)+'</tr>' for line in data)
    return f'<div class="scroll"><table><thead><tr>{cols}</tr></thead><tbody>{body}</tbody></table></div>'
def figure(path,title):
    return f'<figure><figcaption>{esc(title)} · <a href="{path}.pdf">PDF</a></figcaption><a href="{path}.png"><img src="{path}.png" alt="{esc(title)}"></a></figure>'
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Licence granularity | Replication results</title>
<style>
body{background:#f6f5ef;color:#15334a;font:16px/1.55 system-ui;margin:0}main{width:min(94%,1030px);margin:auto;padding:3em 0}
a{color:#05695f;text-underline-offset:3px}h1,h2{font:normal 2.1em/1.15 Georgia,serif}h1{font-size:clamp(2em,4.7vw,3.4em);max-width:890px;margin:.4em 0}
h2{margin:1.5em 0 .45em;padding-top:.6em;border-top:1px solid #93a6a8}p{max-width:780px}small{font-weight:700;color:#067066;letter-spacing:.14em}
nav{display:flex;gap:1.2em;flex-wrap:wrap;margin:1.5em 0}figure,details{background:white;padding:1.1em;margin:1em 0;border:1px solid #d9dfdb;border-radius:8px}
figcaption,summary{font-weight:650}summary{cursor:pointer}img{display:block;margin:1em auto 0;max-width:100%;height:auto}
.scroll{overflow:auto;margin:.8em 0}table{border-collapse:collapse;min-width:100%;font-size:.86em;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #dae2dd;padding:.56em .7em;white-space:nowrap}th{color:#18574e;background:#e3eee9}tr:hover{background:#eff6f3}
code{overflow-wrap:anywhere}footer{padding:1em 0;font-size:.9em}
</style><main><small>REPLICATION MATERIALS &nbsp; / &nbsp; SPECTRUM AUCTIONS</small>
<h1>Licence Granularity and the Threshold Problem in Spectrum Auctions with Interference</h1>
<p>Yanan Wang &nbsp; · &nbsp; Sanchuan Xia</p>
<nav><a href="#figs">Figures</a><a href="#tables">Tables</a><a href="#data">Data</a><a href="#extra">Additional analyses</a><a href="tables/tables.pdf">Printable tables ↗</a></nav>
<h2>When does grouping four cells raise welfare?</h2>
<p>On the 864-cell map without interference, four-cell licences bring local firms into direct competition. The cost of giving one operator all four cells depends on the value of the other three. In both runs the welfare difference changes sign between 25% and 30% of home value.</p>
<p>Entries below are four-cell minus single-cell auction welfare per cell. Each comparison uses 131,072 paired draws. The confirmation sample is independent of the evaluation sample.</p>"""
page+=table('catalog/paired_welfare.csv')
page+='<a href="catalog/paired_welfare.csv">Paired estimates CSV</a><h2 id="figs">Paper figures</h2>'
for j,label in enumerate(['Overlapping bids','Welfare on W12','Optimal licence sizes'],1):
    path=next((ROOT/'figures').glob(f'figure_{j:02}_*.png')).relative_to(ROOT).with_suffix('').as_posix()
    page+=figure(path,f'Figure {j}. {label}')+f'<a href="figures/print/figure_{j:02}.png">Manuscript version · greyscale PNG</a>'
page+='<h2 id="tables">Paper tables</h2><p>Open a table to inspect the estimates. Scroll wide tables horizontally. CSVs retain the original precision. Dashes indicate empty fields.</p>'
labels=['Welfare and local ownership','Paired welfare changes on W8','Welfare crossings','Single-cell licences on W12','Bids and win probabilities on a path','Starting bids and deviation gains','Independent confirmation on W12']
for i,label in enumerate(labels,1):
    path=f'tables/table_{i:02}'
    page+=f'<details><summary>Table {i}. {label}</summary>'+table(path+'.csv')+f'<a href="{path}.csv">CSV</a> · <a href="{path}.tex">LaTeX</a></details>'
page+="""<p>Table 1 includes both runs here. The paper prints the first. In Table 3 a missing first-best crossing with a censoring flag indicates a lower bound on the gap.</p>
<h2 id="data">Explore the data</h2>
<p><a href="catalog/runs.csv">900-run index</a> · <a href="verification/jobs.csv">873 baseline records</a> · <a href="verification/R2/jobs.csv">19 R2 jobs</a> · <a href="verification/R3/profiles.csv">8 R3 jobs</a></p>
<p><a href="analysis/welfare.csv">Welfare decomposition</a> · <a href="verification/comparisons.csv">Licence choices</a> · <a href="verification/R3/mechanism.csv">Local and regional outcomes</a> · <a href="verification/recovered/chain_decisions.csv">Path diagnostics</a></p>
<p>Run <code>python reproduce.py</code> to rebuild the figures and estimates. Use <code>python analysis/export_data.py --arrays</code> for the individual R2 and R3 auction draws.</p>
<h2 id="extra">Additional analyses</h2><details><summary>S1. Alternative allocation rules</summary>
<p>The two columns use different strategy fitting procedures. This comparison combines rule and fitting differences.</p>"""
page+=table('tables/table_S1.csv')+'<a href="tables/table_S1.csv">CSV</a></details>'
for n,label in [('fig2_chain','Path economies'),('fig3_mechanism','Auction mechanisms'),('fig6_wedge','Welfare crossings')]:
    page+=figure('figures/diagnostics/'+n,label)
page+='<footer><a href="#top">Back to top</a></footer></main></html>'
(ROOT/'index.html').write_text(page,encoding='utf8')
