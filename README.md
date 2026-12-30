# Licence Granularity and the Threshold Problem in Spectrum Auctions with Interference

**Yanan Wang and Sanchuan Xia** · Computational replication materials

When a regional firm bids for a package, each local bidder would prefer its neighbours to help beat the regional bid. Combining the cells makes those neighbours compete for the same licence. We ask when the change in bidding outweighs the loss from assigning the entire block to one operator.

**[Tables (PDF)](tables/tables.pdf)** · **[Read the results](analysis/RESULTS.md)** · **[Run catalogue](catalog/runs.csv)** · **[Data guide](DATA.md)** · **[中文说明](README.zh-CN.md)**

## Start with the results

Download the repository as a ZIP and extract it, or clone it. Open **`index.html`** in a browser from the extracted folder. It works offline with the neighbouring files. GitHub displays the HTML source on the website. The links below work directly on GitHub.

![Figure 2. W12 auction and first-best welfare by licence size](figures/figure_02_w12_welfare.png)

### The main comparison

On W12 at zero interference, four-cell licences raise the share of territory held by local operators even when fewer operators win. Welfare depends on how well the winner can serve neighbouring cells. Here λ is the value of each additional cell relative to the home cell.

| λ | Change in auction welfare | First-best cost | Reduction in shortfall | Independent confirmation |
|---:|---:|---:|---:|---:|
| 0.25 | −0.00739 | 0.05462 | 0.04723 | −0.00764 |
| 0.30 | +0.00226 | 0.04499 | 0.04725 | +0.00198 |
| 0.35 | +0.01249 | 0.03474 | 0.04723 | +0.01221 |

Per cell, four-cell minus single-cell welfare, run 1. The first three columns of results use the same evaluation sample. The last uses fresh draws. [Both runs and paired standard errors](catalog/paired_welfare.csv) · [Full decomposition](analysis/welfare.csv)

## Rebuild on a CPU

Use Python 3.11–3.13 in a fresh environment. Run from the directory containing this README.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

This reads the completed experiments, constructs the 900-job index and paired welfare estimates from archived outcomes, regenerates eight CSV tables, checks numerical agreement, and produces six plots in PNG and PDF. New files go to `derived/`. No GPU, solver licence, account or external dataset is required for this step. [Tested package versions](requirements-tested.txt)

| Goal | Command |
|---|---|
| Export draw-level R2/R3 CSVs and original NPZ arrays | `python analysis/export_data.py --arrays` |
| Rebuild the numerical tables only | `python analysis/make_tables.py` |
| Recalculate 186 welfare comparisons | `python analysis/welfare.py` |
| Rebuild the offline page from published files | `python analysis/build_report.py` |
| Verify hashes and rerun the detailed audits | `python prepare.py --hashes --figures` |

The detailed audit refreshes files under `verification/`. Run it in a working copy. [Experiment instructions](EXPERIMENTS.md) include independent replay, the optional Gurobi benchmark, and the Linux/CUDA workflow for fitting new strategies.

## Figures and tables

| Paper figure | Colour PDF | PNG | Submitted greyscale image |
|---|---|---|---|
| 1. Bidders and overlapping licences | [PDF](figures/figure_01_schematic.pdf) | [PNG](figures/figure_01_schematic.png) | [Print](figures/print/figure_01.png) |
| 2. W12 welfare | [PDF](figures/figure_02_w12_welfare.pdf) | [PNG](figures/figure_02_w12_welfare.png) | [Print](figures/print/figure_02.png) |
| 3. Optimal licence sizes | [PDF](figures/figure_03_optimal_g_map.pdf) | [PNG](figures/figure_03_optimal_g_map.png) | [Print](figures/print/figure_03.png) |

[Plotting code](analysis/make_figs.py) · [Additional plots and plotting values](figures/diagnostics/) · [Table code](analysis/make_tables.py) · [LaTeX sources](tables/)

| Table | CSV | Calculation |
|---|---|---|
| 1 | [Local ownership and welfare](tables/table_01.csv) | [Bidder values and payments](verification/R3/mechanism.csv) |
| 2 | [W8 paired changes](tables/table_02.csv) | [Paired comparisons](verification/paired.csv) |
| 3 | [Welfare crossings](tables/table_03.csv) | [Grid comparisons](verification/comparisons.csv) |
| 4 | [Single-cell licences](tables/table_04.csv) | [Baseline jobs](verification/jobs.csv) |
| 5 | [Path results](tables/table_05.csv) | [Selected strategies](verification/chain_selected.csv) |
| 6 | [Starting bids](tables/table_06.csv) | [W8 initialisations](verification/table6.csv) |
| 7 | [Independent confirmation](tables/table_07.csv) | [Paired draws](verification/R3/pairs.csv) |
| S1 · additional | [Alternative allocation rules](tables/table_S1.csv) | [Fitting settings](verification/R2/rule_settings.csv) |

Table S1 is a repository supplement. The two columns use different fitting procedures, so the difference reflects both bidding and allocation settings.

## Project map

- [Simulation code](code/) includes the model, auction solver, learning and job launchers.
- [Baseline records and schedules](results/eq_out/) include 873 JSON/NPZ pairs. [Local game](results/local_game.json) and [solver benchmark](results/gurobi_baseline/) have separate outputs.
- [Follow-up archives and logs](data/) contain the final R2 and R3 runs and original baseline logs.
- [Verification](verification/) includes audit programs, replay estimates, bidder-level diagnostics and intermediate arrays.
- [Analysis](analysis/) contains the welfare calculations, figures, table exports and offline report generator.

The main study uses synthetic auction draws. The [data guide](DATA.md) distinguishes saved arrays, summary estimates and draws regenerated from seeds. Original software notices are retained in [LICENSE](LICENSE) and the solver directories.
