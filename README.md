# Where Should Human Review Go?

**The Limits of Disagreement-Based Allocation in Machine Translation Evaluation** · SRW research draft

[Read the paper](paper/main.pdf) · [Reproduce the experiments](docs/reproduction.md) · [Inspect the main results](results/transfer.csv) · [View the study design](docs/review-plan.md)

A translation team provisionally approves a system using a sample of human ratings. A second analysis of those same ratings, assisted by COMET, disagrees. Should the team spend its remaining budget on these disagreements? What if another language direction has no disagreements and receives no reviews?

We simulate that choice on **19 WMT panels**. We measure where reviews are available, which approvals they reach, and what happens after a reviewer sees additional ratings.

![Reviewing disagreements retrieves 15% of wrong approvals on WMT22–25. Another 13% are reachable locally, while 72% lie beyond the local budget.](docs/review-allocation.png)

*Left* · Errors found by disagreements, additional errors reachable by reranking, and errors beyond any local ranking. *Right* · Circles show disagreement review. Squares use COMET ordering and the human margin. Triangles let the same number of reviews move between directions within a year and domain.

## What changes at the same workload?

The WMT22–25 simulation produced 4,758 wrong approvals across repeated samples. Every policy below receives **26,677 reviews**. A deferral puts a provisional approval on hold after up to 50 more item pairs are rated.

| Review priority | Allocation | Errors found | Recall | Wrong approvals deferred | Correct approvals deferred |
|---|---|---:|---:|---:|---:|
| Human margin | Local | 643 | 13.51% | 506 | 4,917 |
| COMET disagreements | Local | 712 | 14.96% | 551 | 4,901 |
| COMET order first | Local | 962 | 20.22% | 731 | 4,920 |
| COMET order first | Pooled | 1,062 | 22.32% | 803 | 4,730 |
| MetricX gap | Pooled | 1,379 | 28.98% | 932 | 3,314 |

**Why allocation matters.** Of 4,046 errors missed by disagreement review, 3,415 fall outside the reach of any ranking under the original local budgets. Even perfect local selection could find only 1,343 of the 4,758 errors. Pooling raises this ceiling to 2,200. Uniform random review loses recall when pooled, from 4.98% to 2.95%.

These are retrospective counts on fixed panels. Their size reflects repeated sampling of the same systems. The ranking and transfer analyses are exploratory. WMT21 shows little evidence of a gain from pooling COMET order first. Review counts are matched, while actual annotation effort can vary.

## Where pooling fails

![Pooling reviews ranked by MetricX gaps increases recall in 2022 and 2023 but loses recall in 2024. Most WMT24 slots move to English-Spanish.](docs/metricx.png)

At the original budgets, perfect local ranking could recover **631** of the 4,046 missed errors. Permitting transfers raises that ceiling by **857**. The remaining **2,558** exceed capacity in their groups, including 2,314 errors in groups with no slots.

With raw MetricX gaps, pooling raises recall on WMT22–23 but lowers it from 12.20% to 8.10% on WMT24–25. Standardization and mid-percentiles give 7.92% and 8.11% on the later panels. In WMT24, 6,403 of 6,617 pooled English–Spanish reviews concern pairs where either system qualifies. [Yearly results](results/allocation.csv) · [Panel breakdown](results/allocation_panels.csv) · [Ceilings](results/ceilings.csv)

A second experiment sets the budget independently of disagreements. With one review per year, draw and tolerance, the policies each use 48,000 reviews. COMET order first retrieves 20.71% when a nonempty direction is chosen uniformly first and 32.77% when all approvals compete directly. For MetricX gaps the corresponding rates are 23.65% and 45.88%. Its advantage falls to 0.07 percentage points in WMT24–25.

The [cost sensitivity analysis](results/costs.csv) compares the two pooled rules at the original dispute budget. On WMT24–25 COMET order first defers 76 more wrong approvals and delays 1,119 more correct approvals than MetricX gap. The break-even ratio of 14.72 assumes equal cost per review. Actual costs were not observed.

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
