# Reading the results

## Local ownership on the 864-cell map

In the first run at zero interference, a single-cell auction assigns an average of 152.5 cells to local firms. When a neighboring cell is worth 30% of the home cell, four-cell licenses give local firms about 256 cells, held by 64 winners. The mean area won by locals increases from 17.7% to 29.6%. The underlying estimates are in [Table 1](../tables/table_01.csv). The CSV includes both training runs. Each winner holds g squared cells.

The area comparison alone does not determine welfare. At a relative value of 0.25, grouping cells raises local ownership but reduces auction welfare in both runs. At 0.30 the local winners gain 0.02376 per cell in the first run and the regional winners lose 0.02150. The difference is 0.00226. See the [value decomposition](../verification/R3/mechanism.csv) and [confirmation sample](../tables/table_07.csv). The standard errors describe sampling variation at fixed fitted bids.

## Why the welfare ranking reverses

In the first run, the reduction in the auction's shortfall from its own first best is 0.04723 per cell at a relative value of 0.25 and 0.04725 at 0.30. Over the same range the first-best cost of assigning each block to one operator falls from 0.05462 to 0.04499. Subtracting the cost from the reduction gives a welfare change of −0.00739 and +0.00226. See [the underlying estimates](welfare.csv).

The [bidder-specific fits](../verification/R2/size_contrasts.csv) apply the same procedure to both license sizes, without imposing a common bid schedule or a bid floor. At 0.25 and 0.30 the estimates are −0.00704 and +0.00264 per cell. The independent sample gives −0.00711 and +0.00254. Individual deviation estimates for these fits are reported in [the R2 diagnostics](../verification/R2/diagnostics.csv).

## Choosing the license size

The [baseline comparisons](../verification/comparisons.csv) report the maximizing license size under three objectives. In 113 of 192 comparisons the revenue and auction-welfare rankings select the same size. Revenue favors a larger size in the other 79. These counts weight each sampled configuration equally. The grids differ in density.

[Table 3](../tables/table_03.csv) interpolates the first sign change of the best coarse outcome minus the single-cell outcome. If the first-best comparison has no crossing up to 0.5, the first_best_cross field is blank and width_or_lower_bound is a lower bound. On sparse maps both crossings can lie between the same grid points. The interpolated width then need not correspond to an observed disagreement at a sampled value.

## Interference and participation

[Table 4](../tables/table_04.csv) varies physical costs under aware winner determination. The final three CSV columns supply the deviation statistics for Appendix 2. The last row removes the cost between neighboring local winners from the allocation objective and payoffs, leaving costs involving regional firms in place.

[Supplementary Table S1](../tables/table_S1.csv) compares two fitted outcomes at fixed physical costs. The [training settings](../verification/R2/rule_settings.csv) differ. The aware schedules use 65 value knots and 400 bid intervals, with linear interpolation. The blind schedules use 129 knots and 2,000 bid intervals, with explicit withdrawal. The paired standard errors condition on those fitted schedules. The differences combine the effects of the rule and the fit.

Under blind allocation, a positive bidder can win whenever no regional winner covers its cell. With full participation, a winning local with d neighbors bears a cost of d times kappa divided by eight. The [withdrawal test](../verification/replay.csv) evaluates the gain from withdrawing below that cost on W8. The mean gains are 0.00841 and 0.03531 of mean local value at kappa 0.5 and 1. Table S1 uses the schedules that explicitly model withdrawal. The largest measured individual gain in those four blind fits is 0.00445. On 524,288 further draws [the selected deviation](../verification/R2/extra_w8.csv) yields 0.00424 with a standard error of 0.00016.

The path comparisons are separate from the map rankings. [Table 5](../tables/table_05.csv) uses six selected finite-path profiles plus the local game. [The independent checks](../verification/recovered/chain_decisions.csv) give the results for the full set of 96 parameter settings.
