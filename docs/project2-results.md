# Project 2 results (held-out test, cloud GPU run)

Status: results of the run governed by `docs/project2-analysis-plan.md` and `docs/cloud-run-plan.md`, both committed before the run. Numbers are test-set AUROC differences (A minus B), the mean over seeds and over the label budgets 5, 10, 20 and 50 labelled stays per class (**pooled**) unless a budget is named, with a 95% **two-level bootstrap** interval over seeds and test patients. The decision follows the rule fixed in advance: *helps* only if the interval excludes 0 and the mean is at least +0.01; *no benefit of 0.01 or more* only if the whole interval lies in ±0.01; otherwise *inconclusive*. Tables: `results/aggregate/cloud_*.csv`, notebooks `notebooks/executed/20_cloud_results.ipynb` and `21_subgroups.ipynb`.

## What was run

Long stay (6,998 stays) and new high blood pressure (3,511 stays); CLMBR cut to 64 numbers as the primary input, a 64-number diagnosis summary, and the full 769-number CLMBR in a narrow check. Models: logistic regression, an MLP (the no-links twin), SGC, GCN, GraphSAGE, label propagation. Primary block 20 seeds, confirmatory block 5 seeds, inductive check 20 seeds. Hyperparameters were tuned once on the honest network at two label budgets and frozen (tuning was **not saturated** for logistic regression, GraphSAGE and SGC: weight decay 0.5, the edge of the grid, was chosen after the one allowed extension). Run on a Colab T4.

## 1. The pre-registered primary endpoint: no clear benefit

GraphSAGE on the time-respecting honest network minus the no-links MLP, CLMBR 64, pooled:

| Task | Difference | 95% interval | Decision |
|---|---|---|---|
| Long stay | +0.0065 | −0.0044 to +0.0176 | inconclusive |
| Blood pressure | +0.0178 | −0.0052 to +0.0415 | inconclusive |

Both intervals include 0 and reach above +0.01, so we can neither claim a benefit nor claim "no benefit of 0.01 or more". By budget (long stay): **+0.025 at 5 labelled per class** (interval +0.008 to +0.043), +0.004 at 20 (inconclusive), and **−0.070 with all labels** (clearly worse). GCN is worse than the MLP pooled (−0.023 on long stay, interval −0.039 to −0.006; −0.079 with all labels). **With all labels, the network models are worse than the no-links MLP on long stay**, for every input we tried: CLMBR 64 (−0.070), the 769-number CLMBR (−0.032) and the diagnosis summary (−0.047), all with intervals below zero. On blood pressure the sign is also negative with all labels but the intervals include zero (the task is smaller).

## 2. The standard "honest" network looks better than it is

The network used in Project 1 (each stay's list built only from diagnoses before that stay's prediction time) is *not* leak-free at the level of the whole network: a link can carry information recorded after the receiving stay's prediction time (about 38% of long-stay links join two stays of the same patient, and links to other patients' later stays do the same). Limiting links to carry information only from earlier to later stays (**time-respecting**) changes the picture:

| Contrast (GraphSAGE, CLMBR 64) | Long stay | Blood pressure |
|---|---|---|
| Original honest minus MLP | **+0.0255** [+0.013, +0.036] helps | **+0.0285** [+0.005, +0.053] helps |
| Time-respecting minus MLP (primary) | +0.0065 [−0.004, +0.018] inconclusive | +0.0178 [−0.005, +0.042] inconclusive |
| Original honest minus time-respecting | **+0.019** [+0.012, +0.026] helps | +0.011 [−0.003, +0.024] inconclusive |
| Cross-patient links only minus MLP | +0.0205 [+0.011, +0.031] helps | +0.0254 [+0.003, +0.047] helps |

So on long stay about **three quarters of the apparent benefit of the standard honest network disappears** when links are restricted to earlier-to-later direction. The cross-patient-only result shows it is **not specific to a stay seeing its own later record**: links to stays of *other* patients dated later do the same. A caution: restricting direction also removes about half of the links, so part of the drop could be fewer links. The time-respecting **random** network (same count of forward links) is the control for that: real links beat random ones by +0.025 on long stay and +0.027 on blood pressure, so the real structure is informative, but not more informative than using no links at all.

## 3. Random networks hurt; "honest beats random" is mostly that

Honest minus random (time-respecting): GraphSAGE +0.025 (long stay), +0.027 (blood pressure); GCN +0.071 and +0.061 pooled, and +0.175 (long stay) with all labels. Random links actively damage an averaging model, so the gap says random is harmful, not that real is useful.

## 4. Routes by which leakage enters (held-out test)

| Route | Long stay | Blood pressure |
|---|---|---|
| **Own diagnoses** (MLP, leaky minus honest diagnosis summary) | +0.009 (inconclusive) | **+0.134** [+0.082, +0.187]; **+0.190** with all labels |
| **Links alone** (cheating minus time-respecting, honest CLMBR features) | **+0.024** [+0.010, +0.035] (GraphSAGE) | +0.016 [−0.020, +0.043] (inconclusive) |
| Links alone, diagnosis summary with honest features | **+0.028** [+0.012, +0.046] | +0.015 (inconclusive) |

On blood pressure the leak is overwhelmingly in the stay's own diagnoses (the future record contains the diagnosis). On long stay it is absent from the stay's own diagnoses and small but detectable **through the links**. Even with the leak open, the network adds nothing to what the leaky features already give the MLP (blood pressure: −0.025, inconclusive).

## 5. Dose-response (development folds, 3 seeds; exploratory)

How much of the future is let in (0, 30, 90, 365 days, all of it), blood pressure, 20 labelled stays per class:

| Window | MLP AUROC, diagnosis summary (own-diagnoses route) | GraphSAGE gain over MLP, CLMBR (links only) |
|---|---|---|
| 0 (honest) | 0.590 | +0.025 |
| 30 days | 0.619 | +0.023 |
| 90 days | 0.690 | +0.027 |
| **365 days** | **0.854** | **+0.053** |
| all of the future | 0.730 | +0.044 |

The leak is **non-monotone and peaks at 365 days, not with the whole future**, matching the outcome's one-year horizon (the one-year window contains the label; the far future dilutes it). With all labels the diagnosis-summary MLP reaches 0.962 at 365 days. Long stay is flat. This is exploratory (development folds, 3 seeds).

## 6. Homophily does not predict benefit among real networks

Across 11 ways of building the network, the slope of gain on class-insensitive homophily is strongly positive (+0.15 to +0.24) when random networks are included, but that is an artefact: random networks have homophily 0 and always hurt. **Among real networks only the slope is zero or negative** (long stay −0.08 with all labels and −0.28 at 20 per class; blood pressure +0.04 and −0.005, intervals including 0). The guide's hoped-for rule "gain follows homophily" is **not supported** here. Descriptive; 22 points per task, not independent.

## 7. Inductive check (secondary)

Rebuilding the training network from development stays only and attaching test stays at scoring, GraphSAGE minus MLP is **+0.018** on long stay (interval +0.006 to +0.028, meets the "helps" rule) and +0.003 on blood pressure (inconclusive); inductive minus transductive is +0.009 [+0.002, +0.017]. So the transductive set-up is **not** the reason for the weak primary result. Here the inputs also differ slightly (CLMBR refit on development stays), and the inductive "helps" is a secondary analysis, so it does not override the inconclusive primary.

## 8. Sex and ethnicity (held-out test patients; notebook 21)

The key contrasts were repeated within each group, with patients resampled within each group. A group was analysed only with at least 20 test patients and at least 30 positive and 30 negative test stays: long stay by sex (women 415 patients, men 331) and by ethnicity (Hispanic 125, not Hispanic 595); blood pressure by sex (women 280 patients with 45 positive stays, men 159 with 46). Not analysed: Hispanic patients on blood pressure (64 patients, only 17 positive stays), the "other or unknown" ethnicity bucket, and race (groups too small).

| Contrast (pooled over budgets) | Group A | Group B | A minus B (interval) |
|---|---|---|---|
| Primary (GraphSAGE time-respecting honest minus MLP), long stay, sex | women +0.014 | men −0.006 | +0.020 (−0.000 to +0.040) |
| same, blood pressure, sex | women +0.017 | men +0.009 | +0.008 (−0.038 to +0.050) |
| same, long stay, ethnicity | Hispanic +0.010 | not Hispanic +0.007 | +0.003 (−0.018 to +0.028) |
| Leak through the links, long stay, sex | women +0.026 | men +0.015 | +0.010 (−0.019 to +0.041) |
| Leak through own diagnoses, blood pressure, sex | women +0.122 | men +0.155 | −0.033 (−0.147 to +0.073) |

**No clear subgroup differences.** Of 24 between-group comparisons, one has an interval excluding zero: on blood pressure with all labels, the link-route leak is −0.021 in women and +0.078 in men (difference −0.099, interval −0.202 to −0.011). With 24 comparisons that is about what chance alone gives, and each sex has only about 45 positive stays, so it is a lead, not a finding. The main conclusions hold in each group we could analyse, within the limits of small groups; "no detectable difference" is not "no difference".

## 9. Stanford's official few-shot splits (local CPU run; descriptive, not pre-registered)

Labelled stays are the official EHRSHOT few-shot training sets (1 to 128 per class, 3 to 5 replicates each), mapped onto our stays by patient and prediction time (99.6% of the long-stay and 90% of the blood-pressure official stays exist in the trimmed tables; the rest were dropped). The test set is every stay of Stanford's official test patients (long stay 2,192 stays from 1,234 patients; blood pressure 1,158 stays from 713 patients), which differs from our own fixed test set. Frozen hyperparameters, CLMBR 64, intervals from a bootstrap over replicates and test patients. Pooled over 4 to 64 per class (25 runs), as the comparable range to section 1:

| Contrast | Long stay | Blood pressure |
|---|---|---|
| GraphSAGE time-respecting minus MLP (primary contrast) | -0.006 [-0.020, +0.009] inconclusive | +0.023 [-0.002, +0.052] inconclusive |
| GraphSAGE original honest minus MLP | +0.009 [-0.005, +0.024] inconclusive | +0.020 [-0.004, +0.044] inconclusive |
| Original honest minus time-respecting | +0.015 [+0.004, +0.024] helps | -0.003 [-0.021, +0.016] inconclusive |
| Time-respecting minus random time-respecting | +0.020 [+0.007, +0.033] helps | +0.024 [-0.002, +0.048] inconclusive |
| GCN time-respecting minus MLP | -0.036 [-0.059, -0.015] | -0.022 [-0.060, +0.015] |

On the official splits the pattern repeats: no clear benefit of the time-respecting network over the MLP, the standard honest network looks better than the time-respecting one on long stay, and with 128 labelled stays per class GraphSAGE is clearly worse than the MLP on long stay (-0.057 [-0.083, -0.030]). The one budget with a positive interval on blood pressure is 8 per class (+0.039 [+0.001, +0.079]), one of many comparisons. Our own cloud result of +0.025 at 5 per class on long stay does **not** reappear here (4 per class: +0.009 [-0.026, +0.044]), so that small-budget gain should be treated as fragile. The "helps" labels in the table apply the decision rule mechanically and mean only that the interval excludes 0 with a mean of at least +0.01; the GCN row is a clear negative that the three-outcome rule has no word for. Table: `results/aggregate/cloud_official_splits.csv`; script `scripts/phase9_official_splits.py`.

## What we can claim

- With honest, time-respecting links, **no clear benefit** of a patient network over a no-links MLP of the same architecture, at any label budget except possibly the smallest (5 per class, long stay), and **clear harm with many labels**.
- The **standard honest network overstates** the benefit: most of it disappears when links carry information only from earlier to later stays.
- **Two routes of leakage, separated**: own diagnoses (large for blood pressure, absent for long stay) and links (small but detectable on long stay).
- The leak is **non-monotone in how much future is allowed** and peaks at the outcome's own horizon (exploratory).
- Real beats random mainly because random hurts; homophily does not explain benefit among real networks.

## What we do not claim

- That patient networks never help EHR prediction (two tasks, one dataset, one family of network construction).
- A benefit or an equivalence at the primary endpoint (both intervals are inconclusive).
- That the same-patient link route is the cause (the cross-patient-only network shows the same effect).
- Anything about race (groups too small), about groups with too few positive stays (Hispanic patients on blood pressure), or generalisation beyond these two tasks (official splits are in section 9). Sex and ethnicity are analysed in section 8 with wide intervals.
- That the dose-response peak is established (development folds, 3 seeds).

## Related work, and what is and is not new (two searches, not a literature review)

- **Not new: networks often fail to beat simple baselines.** Mueller et al., ["Are population graphs really as powerful as believed?"](https://arxiv.org/abs/2407.17219) (TMLR 2024), found simple baselines on par with graph learning on population-graph datasets. A comparative study on [brain-age regression](https://arxiv.org/pdf/2309.14816) found no graph construction beat an MLP with no edges. Our no-benefit-over-the-MLP result confirms this pattern in an EHR setting; it is not the novelty.
- **Time-respecting message passing exists elsewhere.** A [friend-recommendation GNN paper](https://arxiv.org/pdf/2608.27413) restricts message passing to a temporal neighbourhood to avoid leakage from edges that did not yet exist. That idea is not ours; applying and *measuring* it for patient-similarity graphs is.
- **The risk is visible in the literature.** An [LSTM-GNN on eICU](https://arxiv.org/pdf/2101.03940) builds a patient-similarity graph from diagnoses to predict length of stay; from the abstract-level description its edges do not appear to be time-filtered. We have not read it closely, so we do not claim it is leaky.
- **What we did not find:** a paper that separates, with held-out test patients and many seeds, the routes by which leakage enters a patient-similarity graph (own diagnoses, links to later-dated stays, links to other patients) and shows how much of an apparent graph benefit disappears when links are made time-respecting. This is the candidate contribution. Before writing "first", check Google Scholar and the EHR-graph literature properly; our searches were two queries.

## Limits and what went wrong on the way

Two tasks, one dataset, mutual 10-nearest-neighbour cosine networks, 64-number inputs, hyperparameters not saturated for three models, blood-pressure intervals wide (about 450 positive stays). The Colab T4 was used (an A100 was unavailable). **Bug found and fixed:** the random-network rewiring in the first cloud pass did nothing (it used the length of a 2-row array), so the first random-network cells equalled the honest network; they were dropped and rerun, and the rewiring now fails if more than 10% of links survive. The J1 tuning file mixed columns and one Chrome download limit blocked packs until the page was reloaded; none affected results.
