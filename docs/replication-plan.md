# Revision design record

This is a local record made after viewing the WMT22–25 analyses, before computing the new WMT21 outcomes. It is not a public preregistration. File availability has already been checked. The new panels are earlier data. They may share systems or metric training material with other WMT releases.

The original PDF leads with a mechanically induced cost tie. Its net gain is small, its oracle uses the answers, and a misspecified margin can create a spurious benefit. Its main empirical comparison gives insufficient attention to direct disagreement on matched samples. The bounded check also changes stakes and slopes. Do not claim a general reversal.

## Priorities

1. Derive the joint law of correct additions and losses for matched Gaussian difference estimates. Compare total switches (first order at small positive correlation) to net gain (second order). Do not label elementary paired arithmetic or generic Gaussian threshold sensitivity as a discovery.
2. Evaluate the same human and refitted COMET arms on the six WMT21 news/TED MQM panels en-de, en-ru and zh-en using COMET-DA_2021-refA, excluding reference and synthetic metricsystem outputs. Use complete cases, as many of the top six by human means as are available, the same 50+50, .01/.02, 24 x 250 setup. Do not pool with WMT22–25. Report every eligible panel. Recheck the gross and net forecasts (full-label oracle) versus all-item paired squared correlation, with the target population fixed. Report absolute discrepancies as well as rank. Include naive independent-sample disagreement as a counterfactual coupling with the same marginals.
3. At fixed budget, match limiting forced-inferior error separately for each pair and method on independent simulation draws using the 90th percentile critical value. Evaluate on the main draws. Include the shuffled control, comparisons where only one candidate is acceptable, and a human-free shortlist sensitivity already computed for WMT22–25. Label calibration oracle-only. Examine whether changing the tolerance changes the results. Conditional simulation intervals cannot imply generalization.
4. Retain adverse evidence. Report finite-sample bounds and pointwise exceptions. The earlier Poisson analysis is supporting context. Move it out of the main narrative.

## Input check before the new runs
The WMT21 Russian labels have a maximum of 100 and negatives as low as -400, consistent with the separate word-normalized score in section 3.2 of the shared task report. Clipping them like the other directions would erase most variation. Use clip(score/100,0,1)-1 and report those panels separately, plus the pooled result without Russian. Exclude non-system identifiers beginning with metricsystem. Add a real second independent post-pilot draw on the same pilot to quantify the independent-sample counterfactual. Preserve the first draw under the original seed. The shuffle uses a new permutation in each batch.

## After inspecting the WMT21 outcomes
The large oracle association for gross switches calls for a check with only pilot information. Use the raw 50-item pilot winner's gap, sample standard deviation and positive correlation from the distinct pilot observations, and the known remaining count. Score the event of a correct switch and compare the resulting AUROC against positive pilot correlation, with ties counting half. Evaluate separately for each benchmark collection. This is post hoc. Add a restricted comparison when an unacceptable candidate exists, and compare the leading-order approximation with the exact Gaussian calculation.

## Additional mathematical diagnostic after examining matched outcomes
Reflect the coefficient about the population-optimal slope. Compare multipliers 0, .5, 1, 1.5 and 2 using actual without-replacement samples and known conditional variances. Mirrored coefficients have identical variance and thus identical Gaussian power but different coupling to the human-only decision. Check the discrepancy and stress errors on both collections. This uses full labels by construction and is a mechanism experiment only. Use a new seed prefix 372057.
