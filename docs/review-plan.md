# Revision 3. Decision before computing the new comparison

Internal dated design note, not a public registration. The previous matched outcomes, including the two arms' average wrong and correct rates, were known. WMT20 file availability was checked. No head-to-head error retrieval had been inspected when this note was recorded.

The paper motivates changes in certification with the cost of adjudication. It only counts switches among acceptable candidates, which a team cannot identify from an incomplete audit. A stronger question is whether observed disagreement actually identifies wrong approvals at a fixed volume of reviews. Test how much of the disagreement can be explained by simple low confidence. Normal limits are working rules. Rechecking a case does not imply correcting it.

* Use identical random samples and pilots. Keep the original MQM top six in each panel. Compare WMT22–25, WMT21 and two earlier WMT20 directions (en-de and zh-en, archived COMET-ref). Exclude references and synthetic outputs. Apply the usual utility transform where the scale agrees. Use the same 6,000 draws, two tolerances and 50+50 design. Check MetricX on WMT22–25 and the chrF shortlist separately.
* Primary direction is human approvals, second opinion fitted COMET. Reverse their roles as a falsification of a symmetric disagreement story. Within panel, tolerance and simulation batch, review every approved audit the other method withholds. Compare with the same number of approvals nearest the original upper-limit cutoff, also with standardized cutoff distance, largest metric advantage against the winner, and weakest pilot lead. Split exact ties fractionally. Compare recall of all wrong approvals, precision and fraction sent for review. Report both directions. A fixed 5% queue is a separate budget check ranking by the continuous upper limits. Show 1% and 10% too.
* Analytical prediction under Gaussian optimal linear adjustment and common variances: the better estimate should improve error detection among human approvals, the noisier human estimate should not improve it among assisted approvals. Actual slopes are fitted, variances heterogeneous and errors rare. Do not infer uniform dominance on this basis. Show all collections, including nulls, and distinguish randomization error from cross-panel variation.
* Mask policy names by a random permutation before reading the main recall comparisons, recording a description before revealing labels. This only masks a new numerical contrast. The researchers know the previous paper and the review is simulated. Use the existing independent simulation batches to calculate paired Monte Carlo uncertainty. Treat any later checks as exploratory.

## Follow-up after revealing the ranking key
Raw mean metric disagreement retrieved most errors in the pooled main comparison, with zero hits on several panels. This might depend on the constant score shared by many trials for a given system pair and orientation. Compare a separate queue with only one draw per pair, with the number of disputes or one slot for each nonempty queue. Also measure the share of errors for which the raw score ranks the candidate higher, the error concentration by panel, and equal mixing of the metric and human-cutoff review lists. The mixture simply randomizes between lists, with no fitting. Add a point-estimate-only baseline, chrF as another metric, and the signed raw metric-gap control with reversed sign. The last is a mechanical demonstration of location dependence, not an alternative trained system. All these analyses are exploratory.

## Shared-source check after the small queue experiment
To test the dependence of pair decisions, use a shared 50-source pilot across all six systems, followed by one common random priority order restricted to each pair's remaining distinct outputs. Allocate one review to a nonempty 15-pair queue. Extend the reviewed human audit by up to 50 new distinct pairs and count both wrong and correct approvals that are subsequently withheld. Count the slot as a capacity cap, and report additional pairs actually used. This is a descriptive two-look operation with no sequential error guarantee. Run on both shortlists for the primary panels, and on earlier human shortlists. Also measure how many errors occur in queues with no original disputes.

## Scores for the shared-source comparison
Include the strong simple human baselines from the earlier queues (human point estimate, studentized slack and pilot lead). After observing variable results across panels, add an exploratory score that uses only the sign of the metric gap to prioritize objections and sorts by the original human margin within each group. No threshold is learned. Report later-year reversals even if pooled recall favors the raw score.

## Queue-level capacity decomposition
After observing that most errors fell in queues with zero objections, compute the exact upper bound obtained by allocating the objection count optimally within each queue. Measure actual overlap and matched ordering rules at this same count. Report conditional detection separately from a fixed singleton capacity. Count where the capacity shortfall occurs. The ordinal priority rule is post hoc and has no independent holdout.

## Can the unavailable slots be moved?
The local ceiling is mechanical and a larger budget cannot demonstrate the value of changing the allocation. In a final exploratory check, pool only across different directions in the same year (and domain for WMT21), with identical tolerance and simulation index. Keep the total COMET disagreement count exactly fixed in each pooled list and every approved case unchanged. Compare original cutoff and sign-then-cutoff. Pooling assumes fungible review capacity and comparable normalized units. Report losses as well as gains. Test WMT21 with Russian removed. Do not pool raw metric levels as a recommendation across directions. These are recombinations of the shared draws, not independent replications.

## Second look at the matched workload
The singleton comparisons use much more capacity than the dispute policy. Reuse the existing outcomes of the second look and summarize deferrals and item costs for each policy under the original matched budget, both local and pooled. This exploratory comparison was added after observing the retrieval results and the singleton tradeoff.

## Negative control for priority
Include uniform random review of eligible approvals inside each list at both allocations. Use exact inclusion probabilities. Compare second-look deferrals in simulation batches against local dispute review, retaining both types of deferral.

## Post-hoc revision after examining yearly results

Prior to replay, the three-part split, the decline in pooled MetricX gap on WMT24–25, the pooled singleton counts and the example cost threshold were already known. Reconstruct the shared draws for all primary years. For one review per year, draw and tolerance, integrate uniformly over nonempty directions, then over top-ranked ties in the selected direction. Compare with the best case in the whole group. Use the same scores and exact same number of reviews. Retain the earlier one-per-direction results separately.

For each of COMET and MetricX, compare raw signed gaps, order first, z-scores and mid-percentiles. Use a symmetric reference distribution containing the two orientations of all 15 comparisons in each panel. It uses only metric values on the given shortlist. Scaling should leave local rankings unchanged. Check how many errors the local winners could reach with perfect selection of a direction, and where pooled selections go. Include a historical score fitted on WMT22–23 approvals only, using human slack and the signed gap. It is an exploratory transfer check on already inspected years. Report both one-slot and dispute-count results. The decision-theoretic comparison uses equal per-review cost and reports item counts separately. No new human judgments or uninspected panels enter this revision.

The 2024 panel results motivated a further descriptive count of the 15 pairs receiving raw-gap reviews per panel. Pair indices are zero-based in the same combination order as the simulator. No exclusions or retuning follow this check.

The pair breakdown suggested an additional check using the full human gap. Count selected cases in which either candidate is acceptable at the current tolerance. This is a label-based diagnostic only. It cannot inform ranking. Record it for both budgets, including both local and pooled dispute counts, and retain every direction.

## Shortlist sensitivity

The MetricX year split was originally evaluated on the MQM shortlist. The archived chrF runs subsequently showed a reversal of the pooling contrast in 2024. The WMT24 common-draw check and its direction were known before integration. We report all four years to show where the reversal occurs. All comparisons here are post hoc.

First reproduce the two original series using their own source streams and their own COMET dispute counts. For a paired sensitivity, reuse the MQM source permutations for the chrF shortlist in each direction and reuse the same pilot tie coin for any shared unordered pair. Compare local and pooled ranking within each shortlist. Separately assign exactly one slot per year, draw and tolerance in each shortlist, comparing a uniform nonempty direction first with direct ranking. Use the same slot counts for this second comparison regardless of disputes. Keep the two shortlist denominators separate. Neither analysis estimates a causal effect of choosing systems by a particular metric.

The WMT24 tolerance split in Appendix G was examined after the combined results. It reuses the published one-slot batches. The stricter tolerance accounts for 863 of the 890 MQM errors, which motivates reporting the two denominators separately.

## Shared errors and the third policy

After examining the tolerance split we checked whether the same erroneous decisions reach review in the presence of different competitors. We reran both shortlists on the common draws for WMT22–25, retaining shared error counts after full-menu ranking. The one-slot rule fixes capacity. The direction-first comparator may also change when competitors change. Report both outcomes and their paired difference on common errors. The WMT24 partition into shared and exclusive errors is exploratory. It does not transfer directly to a budget set by dispute counts.

After seeing the COMET order-first versus MetricX gap crossing we included MetricX order first in the loss comparison. All three had already been evaluated on the same draws. The break-even ratios describe observed deferrals under hypothetical costs. We report paired uncertainty for the count differences between the two order-first policies.
