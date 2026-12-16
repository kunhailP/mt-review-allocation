# Analysis plan for the extension

This is a local development note written after reading the earlier WMT22/23 results, the budget-floor diagnostic and the new archive's panel sizes. It is not an external registration. Subsequent changes belong in the changelog. All analyses are retrospective simulations.

1. Retain the existing WMT23 Poisson audit as a separate analysis. Report the 60 cells, the 26 previously designated informative cells and an exploratory split at true gap versus tolerance. Keep the original common floors as sensitivities, never as a validity guarantee.
2. Run a matched, fixed-count audit on all 11 WMT22–25 MQM panels available in the specified archive. Use the 15 pairs among the best six by clipped human mean. Also form shortlists without using human scores, using chrF. Compare on identical paired samples. Primary comparator is a human-only estimator using all known zeros. The primary fixed evaluator is the archived COMET family. Add chrF, MetricX, pilot choice among the three, and a frozen COMET coefficient. Randomize pilot ties. Nominal one-sided error .10, epsilon .01 and .02, pilot 50. Retain small panels, explicitly flag censuses. The human reference target is capped loss with identical outputs sharing a label.
3. Report means over all cells at 50 additional distinct pairs, a curve across budgets, correct, wrong and deferred decisions, paired switches, risk when the inferior candidate is imposed at nine tenths of its actual gap, and the J50 floor effect. Compare the results for newer panels. Include coverage and error at the smallest budgets. Use independent random streams by panel and pair with the same streams for all methods within pair. Quantify simulation precision by repeated batches. Do not interpret these intervals as uncertainty across tasks.
4. Additional conservative sensitivity using a finite-population betting test if feasible. Its construction and tuning are exploratory. Do not select new thresholds for the original experiment.

## Implementation log

An initial smoke run of the stress diagnostic placed the better system in the candidate role. This produced correct certificates where every certificate should have been wrong. The orientation was corrected in both engines, with consistency checks and complete reruns. No result using that incorrect orientation is retained. For censuses with fewer than 50 remaining distinct pairs, evaluate the observed finite population. The fixed-count analysis uses 24 independent batches of 250 draws per pair and menu. An exploratory sample split uses batches 1–12 to classify human-only issuance at 50 and 13–24 to estimate the matched switch contrast.

## Follow-up after inspecting the matched curves

Compare the normal rule at 50 post-pilot items against arm-specific empirical critical values. Fit these on WMT22–23 forced inferior candidates using the limiting threshold just below their actual deficit and evaluate once on WMT24–25. This is a post-hoc transport diagnostic, since the base comparison already used all panels. Include a placebo with COMET differences shuffled within the nonidentical population independently for each block. Decompose the change in issuance at acceptable candidates by exchanging the point estimate and the plug-in margin in both orders. No claim of causal mediation.

## Stability check
After observing the most negative first-crossing effect among 330 COMET cells, inspect it on a new random stream of 100,000 audits. Use the suffix minimum of the issuance curve as a sensitivity across all cases. This checks simulation instability on the same population, not selection of a new task.

## Oracle diagnostic
After studying the matched gains and the PPSR definition, derive the conditional Gaussian power difference. Estimate it using the full finite population and 6,000 fresh pilots per primary pair, seed prefix 982213. Use a common correlation of .21 for the distance-only comparison, rounded from the pooled within-pair correlation. Compare rank associations with the simulated net gain at 50 and its within-pair tolerance change. These checks are descriptive and use answers unavailable at audit time. The example with the largest absolute change is selected for illustration.
