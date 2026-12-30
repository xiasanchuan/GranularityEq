# Using the simulation data

[catalog/runs.csv](catalog/runs.csv) lists each job once, keyed by stage and job. Paths start at the repository root. For a follow-up, open the file in the arrays column and locate the exact archive_member inside it. The record column points to a JSON file or a stage summary. Blank row counts indicate that the baseline files store fitted schedules and summary statistics.

| Stage | Jobs | Where to start |
|---|---:|---|
| Baseline and variants, including path experiments | 873 | [Job parameters and estimates](verification/jobs.csv), [JSON and NPZ pairs](results/eq_out/) |
| R2 audit, core and blind | 19 | [Jobs](verification/R2/jobs.csv), [archives](data/Granularity_R2_results/) |
| R3 repeated fits and confirmation | 8 | [Profiles](verification/R3/profiles.csv), [archive](data/Granularity_R3_results/) |

These are simulated markets. The saved observations are outcomes under the fitted strategies. The baseline records do not contain a full panel of bidder valuations for each draw. See [replay instructions](EXPERIMENTS.md) for regeneration from seeds. The local game and Gurobi benchmark are separate from the 900 jobs.

## Reading a baseline strategy

```python
import numpy as np
with np.load("results/eq_out/W12/g12_k0.25_s0.npz", allow_pickle=False) as a:
    for name in a.files:
        print(name, a[name].shape, a[name].dtype)
```

Use the JSON with the same stem for model settings and outcome estimates. W8 and W12 have 256 and 864 cells respectively. In a square block, g is the side length, so g = 2 gives four cells. The interference parameter is κ. In the local extension, λ measures the value of each extra cell relative to the home cell. See [the analysis](analysis/RESULTS.md) for the welfare decomposition.

## Reading individual auctions

Run `python analysis/export_data.py --arrays`. Under derived/data/ each follow-up job has its original strategies.npz and a samples.csv with headers taken from the array metadata. R3 also has confirmation.csv for fresh draws. For example, compare these directories under derived/data/R3/ for run 1 at λ = 0.30.

- W12_s1_g2_lam0.3
- W12_s1_g1_lam0

Keep the original row order. Subtract single-cell welfare from four-cell welfare row by row within the same run and sample. [paired_welfare.csv](catalog/paired_welfare.csv) reports the mean of these per-cell differences and their sample standard deviation divided by the square root of the draw count. Each R3 comparison uses 131,072 draws. The three values of λ share a single-cell reference within each run. Evaluation and confirmation correspond to [Table 1](tables/table_01.csv) and [Table 7](tables/table_07.csv), respectively.

For plotting without exporting individual auctions, use [welfare.csv](analysis/welfare.csv), the [numerical tables](tables/), or the [plotting script](analysis/make_figs.py) that reads the saved results directly.
