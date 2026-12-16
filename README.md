# Which Errors Reach Human Review?

**The Limits of Disagreement-Based Allocation in Machine Translation Evaluation** · SRW research draft

[Read the paper](paper/main.pdf) · [Reproduce the experiments](docs/reproduction.md) · [Inspect the main results](results/transfer.csv) · [View the study design](docs/review-plan.md)

A translation team can mistakenly approve a system that trails its rival by more than the allowed margin. If the team reviews every approval disputed by a COMET-assisted analysis, a language direction with no disputes receives no reviews. Which wrong approvals can a better ranking reach, and which require moving or adding review slots?

We simulate that choice on **19 WMT panels**. We measure where reviews are available, which approvals they reach, and what happens after a reviewer sees additional ratings.

![Of 4,046 missed errors on WMT22–25, 15.6% are recoverable locally, another 21.2% with pooling, and 63.2% exceed the pooled budget.](docs/review-allocation.png)

*Left* · Among misses, dark green denotes the share recoverable by perfect local ranking, light green the extra share recoverable by pooling, and gray the residual shortfall. *Right* · Recall among all wrong approvals for disagreement review (circles), local COMET order first (squares) and pooled COMET order first (triangles).

## What changes at the same workload?

On the six highest-rated systems per panel by mean human utility (MQM), the WMT22–25 simulation produced 4,758 wrong approvals across repeated samples. Every policy below receives **26,677 reviews**. A deferral puts a provisional approval on hold after up to 50 more item pairs are rated.

| Review priority | Allocation | Errors found | Recall | Wrong approvals deferred | Correct approvals deferred |
|---|---|---:|---:|---:|---:|
| Human margin | Local | 643 | 13.51% | 506 | 4,917 |
| COMET disagreements | Local | 712 | 14.96% | 551 | 4,901 |
| COMET order first | Local | 962 | 20.22% | 731 | 4,920 |
| COMET order first | Pooled | 1,062 | 22.32% | 803 | 4,730 |
| MetricX gap | Pooled | 1,379 | 28.98% | 932 | 3,314 |

**The limit of pooling.** Of the 4,046 misses, perfect local ranking could recover 631 and sharing slots across directions could add at most 857. The remaining **2,558 misses (63.2%)** exceed the pooled budget. Of these, 2,314 occur where no direction in the group has a dispute. The [ceilings](results/ceilings.csv) preserve each year, domain, draw and tolerance.

These are retrospective counts on fixed panels. Their size reflects repeated sampling of the same systems. The ranking and transfer analyses are exploratory. WMT21 shows little evidence of a gain from pooling COMET order first. Review counts are matched, while actual annotation effort can vary.

## What changes with the shortlist?

The local constraint persists. Of the errors missed by disagreement review, even a perfect local ranking would miss **84.4% on the MQM shortlist** and **86.7% on the chrF shortlist**. Both use the same human criterion for a wrong approval. The two shortlists share 95 of 165 system pairs.

![The sign of the change in recall for MetricX gap ranking differs across the two system shortlists in WMT24 under both review budgets.](docs/metricx.png)

Each row compares MetricX gap policies within a WMT24 shortlist, in percentage points of error recall. The first two rows use dispute counts. The third gives each group one review and changes the baseline. Brackets give 95% Monte Carlo intervals conditional on the panels.

| WMT24 comparison | MQM shortlist | chrF shortlist |
|---|---:|---:|
| Original draws, pooled versus local dispute slots | −7.42 [−10.02, −4.81] | +6.77 [5.09, 8.45] |
| Common draws, pooled versus local dispute slots | −7.42 [−10.02, −4.81] | +6.56 [4.60, 8.52] |
| Common draws, one slot, direct versus direction first | −7.90 [−10.17, −5.64] | +16.70 [14.42, 18.98] |

**Original runs.** At their own dispute budgets, both shortlists gain from pooling MetricX gaps in WMT22–23. On WMT24–25 the change is −4.11 points on MQM and +4.32 on chrF. In WMT24, two English–Spanish pairs absorb 3,534 of 7,719 pooled reviews on MQM. Both pairs are absent from the chrF shortlist.

**Common draws.** The two lists share source permutations and pilot tie coins on overlapping pairs. Dispute counts remain free to vary (7,719 MQM, 8,037 chrF). With one review per group each list receives 12,000 slots. Direct selection finds 94 of 890 errors on MQM and 788 of 2,028 on chrF. The difference in signs is clearest at the [stricter tolerance](results/shortlist_wmt24_tolerance.csv).

**The same wrong approvals.** After ranking each full shortlist, we count hits on the [641 shared WMT24 errors](results/shortlist_shared.csv), all at the stricter tolerance. Direct selection finds 20 with MQM competitors and 127 with chrF competitors. Choosing the direction uniformly first finds 106 and 129 in expectation. Among the shared errors, the estimated recall changes for direct versus direction-first selection are −13.42 pp on MQM and −0.31 pp on chrF. Their difference (chrF minus MQM) is **+13.10 pp** (paired 95% Monte Carlo interval, 9.54 to 16.67). The interval for chrF alone spans zero (−3.72 to +3.09 pp).

The observed net gain on chrF comes entirely from the [1,387 errors exclusive to that list](results/shortlist_wmt24_strata.csv). This diagnostic concerns the one-slot rule. It does not identify the cause of the original dispute-budget reversal.

[Original shortlist comparison](results/shortlist.csv) · [Common draws](results/shortlist_common.csv) · [Panel counts](results/shortlist_panels.csv) · [Reproduction guide](docs/reproduction.md#shortlist-sensitivity)

## Deferrals and costs

At 9,689 pooled WMT24–25 reviews on MQM, MetricX gap defers 106 wrong and 561 correct approvals. COMET order first defers 182 and 1,680. MetricX order first defers 183 and 1,618. With equal cost per review and no per-item charge, the [break-even ratios](results/costs.csv) against MetricX gap are 14.72 for COMET order first and 13.73 for MetricX order first. Only the latter crossing changes which of the three has the lowest observed loss. The order-first rules differ by just one wrong approval deferred (paired Monte Carlo interval −19.6 to 21.6). Costs are hypothetical.

## Quick start

Use Python 3.12 on Linux. The included aggregate results suffice for the checks and figures.

~~~bash
git clone https://github.com/kunhailP/mt-review-allocation.git
cd mt-review-allocation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
make verify
~~~

Run **make paper** with TeX Live and BibTeX to build the manuscript. For a full rerun from the pinned WMT archive, see the [reproduction guide](docs/reproduction.md#full-experiment).

## Repository guide

| Path | Contents |
|---|---|
| [paper/](paper/) | Manuscript, LaTeX source, bibliography and figures |
| [src/](src/) | Data preparation, paired simulations, allocation policies and plotting |
| [results/](results/) | Aggregate tables, panel breakdowns and simulation batches |
| [tests/](tests/) | Statistical checks and consistency tests |
| [docs/](docs/) | Analysis history, masked comparison and reproduction instructions |
| [archive/](archive/) | Aggregate inputs for the earlier WMT23 comparison |

## Research status and attribution

This repository contains a working draft. The study uses existing [MT Metrics Eval](https://github.com/google-research/mt-metrics-eval) scores. Source sentences, translations and individual human annotations are excluded. Project code is distributed under the [MIT license](LICENSE). Data, metrics and the [ACL style files](https://github.com/acl-org/acl-style-files) retain their respective terms.

The [analysis notes](docs/review-plan.md) distinguish the initial comparison from follow-up work.
