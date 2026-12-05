# Project 2 analysis plan

Committed and pushed **before any confirmatory run** (the commit time on GitHub is the record). Written 2026-12-02, amended 2026-12-02 after an independent review (Opus) of the cloud run plan.

## Disclosure: what was seen before this plan

Notebooks 18 and 19 used the **development folds** and were read while we decided what to do next. They are exploratory. The primary endpoint below was **chosen after seeing those results** (which suggested the honest network adds little), so it is a pre-specified confirmatory test of an exploratory hint, not a blind hypothesis. What this plan does protect against is further choices after the held-out test is scored: settings are frozen first and the decision rule is fixed.

The **held-out test patients** (the fixed 20% from `make_splits(test_seed=0)`) were used once before, for the single full-label run in notebook 18. Nothing else has touched them.

## A design change made on review: the honest network was not fully time-safe

Project 1's "honest" network builds each stay's diagnosis list from events before **that stay's** prediction time. But a patient has several stays, and about 38% (long stay) and 29% (blood pressure) of honest links join two stays of the **same patient**. A later stay's honest list can include diagnoses recorded after an earlier stay's prediction time, including the outcome of that earlier stay. Because links are symmetric, the earlier stay receives its own future from its later stay through message passing. The random network has almost no same-patient links, so "honest minus random" also mixes "similar other patients" with "my own later history".

So we define, from the same honest network, and fix them now:

| Network | Links kept |
|---|---|
| `honest` | all (as in Project 1; the earlier results) |
| `honest_tr` (**time-respecting, primary**) | a link carries information only from the earlier stay to the later one (the receiving stay never gets information recorded after its own prediction time). Cross-patient and same-patient links alike |
| `honest_xp` | cross-patient links only, both directions (same-patient links removed) |
| `cheating` | the whole-record network, as before |
| `random` | `honest` rewired degree-preservingly, **a new rewiring for every seed** |

The gap between `honest` and `honest_tr` is itself a result: how much apparent benefit comes from a stay receiving its own later history.

## Questions

1. **Does a leakage-safe (time-respecting) patient network help a prediction model?** vs the same model with no links, and vs a random network.
2. **Does it help when labels are few?**
3. **How much does leakage inflate the apparent benefit, and through which route?** Three routes: the stay's own diagnoses, links between different patients, and same-patient links that run backwards in time.
4. **Is the benefit related to how well the links agree with outcomes** (homophily)? Descriptive.

## Primary endpoint (one, chosen in advance)

> On the held-out test patients, for **long stay**, with CLMBR (64 numbers) as the input, the mean over **20 seeds** of **AUROC of GraphSAGE on the time-respecting honest network (`honest_tr`) minus AUROC of the MLP on the same inputs**, averaged over the label budgets of 5, 10, 20 and 50 labelled stays per class.

Why: it is the cleanest test of whether links help (same architecture, inputs and labels; only the links differ), on the better-powered task (6,998 stays, 25% positive), with a network that cannot hand a stay its own future.

**Uncertainty:** a **two-level bootstrap**, resampling seeds (which labelled stays were drawn and the initialisation) and test patients, because the variance from *which* few labelled stays are drawn is large (standard deviation up to 0.04 at 5 per class) and resampling patients alone would be too narrow.

**Decision rule:**
- the network is said to **help** only if the 95% interval excludes 0 and the mean is at least **+0.01**;
- it is said to give **no benefit of 0.01 or more** (an equivalence claim) only if the whole 95% interval lies inside **±0.01**;
- anything else is reported as inconclusive, with the interval.

Everything else is **secondary or exploratory** and labelled so.

## Secondary questions (comparisons fixed now)

| Question | Comparison |
|---|---|
| Same, blood pressure | primary endpoint on new high blood pressure |
| Self-history route | `honest` minus `honest_tr`, GraphSAGE, CLMBR input (isolates a stay receiving its own later history) |
| Link route | `cheating` minus `honest_tr`, CLMBR input (no leak in the features) |
| Own-diagnoses route | leaky minus honest diagnosis features, MLP |
| 2×2 on the diagnosis summary | features (honest, leaky) × links (none, honest_tr, cheating), GraphSAGE and MLP |
| Network vs random | `honest_tr` minus `random` |
| Label propagation | vs logistic regression, per network |
| Dose-response | apparent gain (network minus MLP) against the leak window (0, 30, 90, 365 days, all) |
| Homophily vs benefit | slope of (network model minus MLP) on class-insensitive homophily across graph variants; descriptive, bootstrap over tasks |
| Subgroups | AUROC by sex and by ethnicity, groups of 20 or more patients only |
| Inductive protocol | the primary endpoint with test stays absent in training (below) |

## Protocol

- **Splits:** patient-grouped. Development pool for training and tuning; the fixed test patients for confirmatory scoring.
- **Hyperparameters:** tuned **once**, on the honest network, scored only on development-fold validation stays, at **two label budgets (20 per class and all labels)** so a model is not under-tuned for few labels. The configuration with the best mean validation AUROC over the two budgets and over tasks and inputs is frozen for every network, budget and seed. If the best value sits on the edge of a grid axis, that axis is extended **once** by one step (learning rate 3e-4 and 3e-2; weight decay 5e-5 and 5e-1) and that model is retuned. Nothing is tuned per condition.
- **Seeds:** 20 for the primary cells (long stay and blood pressure, CLMBR 64, `honest_tr`, `honest_xp`, `random`, GraphSAGE and MLP), 5 for the remaining confirmatory cells. A seed changes the labelled draw and the initialisation; the test patients are fixed.
- **Labelled draw:** identical for every model and network within a seed and budget, and drawn only from the development pool.
- **Standardisation:** fitted on development stays only.
- **Models:** logistic regression, MLP (no-links twin), SGC, GCN, GraphSAGE, label propagation. GAT is dropped from the confirmatory runs (it is slow and added nothing in notebook 18); its development-fold results remain in notebook 18.
- **Transductive** is primary. **Inductive check (primary endpoint, secondary status):** the training graph is rebuilt from **development stays only** (mutual 10 nearest neighbours among them), and each test stay is attached only at inference by its 10 nearest development stays, with no test-to-test links. The CLMBR 64 PCA and standardisation are refit on development stays only. SGC is excluded (it caches its training-time propagation).
- **Reporting:** AUROC and AUPRC only (an F1 with a threshold taken from the labelled prevalence is not meaningful at ten labels). Two-level bootstrap intervals. No p-values for graph-variant relationships.
- **Equivalence and null claims** follow the decision rule above; we make no claim that "GNNs do not help EHR prediction" in general.

## What would change our mind

- If the primary interval is inside ±0.01 we report no benefit of 0.01 or more, whatever the exploratory runs suggested.
- If tuning picks an extended-grid edge twice we say tuning was not saturated.
- If the 2×2 shows the link route is no larger than noise, we say the leak travels through the stay's own diagnoses.

## Known limits (stated in advance)

Two tasks, one dataset, one family of network constructions (cosine on diagnoses, mutual nearest neighbours), the trimmed course tables, and about 450 positive stays for blood pressure, so its intervals will be wide. The homophily regression has 11 variants per task and is descriptive only.
