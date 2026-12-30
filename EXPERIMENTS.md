# Reproducing the tables and figures

All paths below are relative to the repository root unless a different directory is specified. CSV paths in the table are relative to verification/. The baseline summaries use the original sweep. R2 and R3 identify separate sets of simulations.

| Paper item | Source and calculation |
|---|---|
| [Table 1](tables/table_01.csv) | R3/pairs.csv gives the welfare and first-best contrasts against g = 1. Match seed and lambda to R3/mechanism.csv. Local winners equal local_area times 864 divided by g squared. The first-best cost is minus delta_first_best. Adding delta_auction to this cost gives the shortfall reduction. The paper prints run 1. The CSV includes both runs. |
| [Table 2](tables/table_02.csv) | paired.csv gives change and paired_se for W8 at zero interference. Recompute with paired.py using the saved W8_lam schedules. |
| [Table 3](tables/table_03.csv) | wedges.csv gives the interpolated auction and first-best crossings. comparisons.csv contains the differences at grid points. first_best.csv gives separate first-best calculations. |
| [Table 4](tables/table_04.csv) | Filter jobs.csv to W12, g = 1 and aware winner determination. Keep the no-local-pair case separate. The complete records in results/eq_out/W12 include regional areas and first-best outcomes. The CSV also retains the three deviation diagnostics summarized in Appendix 2. |
| [Table 5](tables/table_05.csv) | chain_selected.csv identifies the schedules. Use the aware rows at n = 128 in CHAIN_fine and CHAIN_avg, and results/local_game.json for the local game. The local game win probability is min(1, m_star / alpha), where m_star estimates m in Remark 1. |
| [Table 6](tables/table_06.csv) | table6.csv contains the W8_sel jobs. Take the larger of eps_local_abs and eps_regional_abs for each initialization. |
| [Table 7](tables/table_07.csv) | R3/pairs.csv contains confirm_welfare and confirm_welfare_se. R3/profiles.csv supplies worst_local and worst_regional for the evaluation sample. |
| [Supplementary Table S1](tables/table_S1.csv) | Select aware_blind in R2/paired.csv. Columns w and w_se give the aware minus blind difference and paired standard error. R2/jobs.csv gives each level. R2/rule_settings.csv records the two training resolutions and the paired evaluation. |
| Figure 1 | fig1_schematic.pdf illustrates the map construction. |
| Figure 2 | fig4_w12_welfare.pdf uses results/eq_out/W12/table.json. |
| Figure 3 | fig5_optimal_g_map.pdf uses the same sweep to select the maximizing license sizes. |

The plotting script keeps the original LaTeX filenames. The figures folder uses the final figure numbers. The optional --extras flag of analysis/make_figs.py produces three additional diagnostic plots. These are outside the paper.

## CPU checks

Run `python prepare.py --hashes --figures` first. This checks the stored inputs and recalculates the summary statistics. The quick run uses the saved paired simulations, replay and confirmation arrays. To repeat the longer computations below, work in a copy. Regenerating draws or fitting new schedules can change binary file hashes. Floating point results can vary with library and hardware versions.

From verification/, use the following for the W8 paired comparison, first-best calculations and mechanism diagnostics.

```sh
python paired.py
python first_best.py
python replay.py
```

The optional command `python verification/R3/strip_replay.py` checks welfare for all eight R3 runs without using saved winners. It reconstructs bids from the saved strategies and solves the allocation by dynamic programming over six strips. Each output line gives the largest absolute discrepancy in evaluation welfare, evaluation first-best welfare and confirmation welfare, in that order. It uses the original evaluation and confirmation seeds.

From verification/R3/, run both independent checks of the eight profiles. The two integers specify the zero-based worker index and the number of workers. The commands here use a single worker. The first reconstructs allocations and searches over bid ticks, and the second recomputes the stored deviation estimates and standard errors. These runs can require substantial CPU time and memory.

```sh
python audit.py
python replay.py 0 1
python replay.py 0 1 --gains
python tables.py
python check_theory.py
python check_bounds.py
```

From verification/R2/, the following commands recalculate the contrasts and the additional held-out and smoothing estimates.

```sh
python audit_r2.py
python confirm.py old
python confirm.py refit
python confirm.py blind
python smooth.py 0.25
python smooth.py 0.3
python smooth.py 0.35
python extra_w8.py
python summary.py
python compare_profiles.py
```

From verification/recovered/, the following optional checks use the merged baseline schedules. archive.csv identifies the 389 schedules originally stored separately. The three parts are disjoint.

```sh
python inventory.py
python verify_small.py
python replay_new.py chain 65536
python replay_new.py blind 32768
python replay_new.py zero 32768
python complete_zero.py 0
python complete_zero.py 1
python complete_zero.py 2
python confirm.py
python extra.py coarse
python extra.py w8
python extra.py init
python positive.py
python control.py
python sparse.py 0
python sparse.py 1
python sparse.py 2
python summarize.py
```

## Fresh simulations on Linux with CUDA

Use an environment with a CUDA-compatible PyTorch build and the dependencies in requirements-gpu.txt. The optional Gurobi benchmark also requires gurobipy and a suitable license. Use fresh output folders so that the launchers do not skip jobs with existing results. The original settings, seeds and sample sizes are in each job record and in the two follow-up plan.json files.

For the baseline, start at the repository root. Adjust the visible device list as needed. Wait for each plan to finish before starting the next one. The pool writes the sweep summaries after completing a plan.

```sh
mkdir fresh
cd fresh
python ../code/ge_equilibrium.py check --device cuda:0
python ../code/ge_bench.py selftest --device cuda:0
python ../code/ge_equilibrium.py sweep --preset W8 --kappas 0,0.25,0.5,1 --devices cuda:0
python ../code/ge_equilibrium.py table --preset W8
for plan in step3 step4 step5 step6 step7 step8
do
  python ../code/run_pool.py --plan "$plan" --devices cuda:0 || exit 1
done
python ../code/local_game.py
```

From code/Granularity_GPU_R2/, run the three roles in the foreground. Each writes its own results. The role audit evaluates the saved schedules at positive interference. The role blind fits schedules under blind winner determination.

```sh
python run.py pool core
python run.py pool audit
python run.py pool blind
```

From code/Granularity_GPU_R3/, start each role once. The two processes must see the same output directory. The default device counts are four for pu1 and two for pu3. With one GPU, run the roles in sequence using `--devices cuda:0` on each pool command.

```sh
python run.py pool pu1
python run.py pool pu3
python run.py status
python run.py pack
```

For a new comparison, place the three R2 archives and the combined R3 archive in the matching data subdirectories of a separate working copy. Run the audit scripts there. The reference manifests and several assertions describe the original samples. Keep the distributed copy for comparisons.

## Table exports and baseline logs

Run `python analysis/make_tables.py` to produce the seven paper tables and Supplementary Table S1 as CSV files under derived/tables/. The script compares each row of estimates with the corresponding LaTeX table, including standard errors and the lower bounds in Table 3. It also runs as part of prepare.py. To typeset the paper tables and supplementary comparison together, run `pdflatex tables.tex` twice in tables/.

The commands below regenerate the additional plots, measure GPU throughput and run the optional Gurobi comparisons. Use a fresh directory for new benchmark output. The Gurobi comparison uses the same two sets of 100 instances for each thread count.

```sh
python analysis/make_figs.py --data results/eq_out --local_game results/local_game.json --extras --out derived/extras
python code/ge_bench.py bench --device cuda:0 --presets W8,W12
for scale in 1 0.4
do
  for threads in 1 120
  do
    python code/ge_gurobi_baseline.py --preset W12 --g 1 --kappa 0.5 --n_inst 100 --n_crit 3 --device cuda:0 --local_scale "$scale" --threads "$threads" --out "derived/gurobi_${scale}_${threads}.json"
  done
done
```

The 890 original baseline logs are in data/baseline_logs.tar.gz. The historical script code/run_step3.sh is included for reference. The pooled workflow above already covers Step 3. Run it only once.

## Welfare accounting and bidder-specific schedules

Run `python analysis/welfare.py` from the project root. The output in derived/welfare.csv reproduces [the welfare calculations](analysis/welfare.csv) for the 180 W12 baseline comparisons and the six estimates in the CSV for Table 1. For a partition with side length g, the change in welfare equals shortfall_reduction minus first_best_cost. Each comparison uses the single-cell outcome from its own experiment. A negative first_best_cost means the planner gains from grouping.

Run `python verification/R2/compare_profiles.py` to recompute the [size comparisons](verification/R2/size_contrasts.csv) and [supplementary rule comparisons](verification/R2/rule_settings.csv). For the size comparison the script checks that the training settings and code agree apart from g and lambda. It uses the R2 core schedules with seed 0, fitted separately for each bidder. The two samples come from the saved auction outcomes and the independent replay by confirm.py. Each has 131,072 draws. Table 1 uses the strip-specific four-cell fit for seed 1. Table 7 reports both seeds on independent draws.

For Table S1, the aware column uses the baseline W8_lam and W12 schedules and linear interpolation. The blind column uses explicit participation and a finer bid grid. Both columns share evaluation draws, physical costs and the welfare calculation. Pairing controls simulation noise at fixed schedules. It cannot separate changes due to the allocation rule from changes due to the fitting procedure.
