# Phase 5 results: team plan, trimmed data

Two tasks (`guo_los`, `new_hypertension`), five seeds of development folds, one scored
held-out test set (patients fixed across seeds). Numbers are AUROC. Aggregates only;
the per-fold and per-seed files stay local (`results/phase5/`).

## Held-out test (95% patient-bootstrap intervals, seeds averaged)

| Task | CLMBR+LR | CLMBR+GraphSAGE honest | leaky | random |
|---|---|---|---|---|
| guo_los | 0.795 (0.765-0.822) | 0.828 (0.803-0.852) | 0.814 | 0.815 |
| new_hypertension | 0.627 (0.568-0.683) | 0.693 (0.608-0.773) | 0.667 | 0.696 |

GraphSAGE minus CLMBR+LR: guo_los +0.033 (0.013 to 0.054); new_hypertension +0.066
(-0.011 to 0.139).

Leakage probe, diagnosis SVD + GCN (CLMBR does not change with the condition):

| Task | honest | leaky | random |
|---|---|---|---|
| guo_los | 0.752 | 0.734 | 0.660 |
| new_hypertension | 0.690 | 0.776 | 0.623 |

Leaky minus CLMBR+LR on hypertension: +0.149 (0.064 to 0.220), against +0.063
(-0.039 to 0.155) honest.

## Development (5 seeds x 5 folds)
- Best honest input is CLMBR + GraphSAGE for both tasks (0.815; 0.708). It beats CLMBR+LR
  in 5/5 seeds (+0.022; +0.050). Other GNNs do not beat the linear baseline except GAT on
  CLMBR for hypertension.
- Leakage: leaky minus honest is +0.11 to +0.21 on hypertension in 5/5 seeds, about 0 on
  guo_los.
- Honest minus random rewiring is positive in 5/5 seeds for every graph-derived input.

## Findings
1. **Leakage is task dependent.** Large for new-diagnosis hypertension, absent for length of stay.
2. **The honest graph carries signal for graph-derived inputs** (diagnosis SVD+GCN, test:
   +0.09 and +0.07 over random).
3. **With CLMBR input, the real graph is not clearly better than a random one on the
   test set** (0.828 vs 0.815; 0.693 vs 0.696). Part of the GNN gain over CLMBR+LR is a
   model effect, not neighbourhood information. The development folds show a larger gap, so
   treat this as unresolved.
4. **Hypertension is under-powered.** About 10% of the test patients are positive; the
   interval on the GNN gain includes zero.

## Temporal check (pre-declared)
Train before the cutoff year, score test stays after it. guo_los: GraphSAGE +0.078
(0.032 to 0.124) over CLMBR+LR, random +0.053. new_hypertension: +0.048 (-0.126 to 0.273),
uninformative. The guo_los gain survives a calendar-time split.

## Not done / limitations
- Frozen CLMBR + LR stands in for the autoregressive CLIMBR model.
- GNN hyperparameters were fixed, not tuned.
- Only 2 of the tasks went through Phases 2-5; few-shot curves were skipped.
- Seeds vary the development folds and walk/model seeds, not the test patients.

## Verdict and next step
Plan results are a defensible, partly positive paper: a task-dependent leakage effect with
a clear honest-vs-leaky gap on hypertension, and a modest, significant GNN gain on length of
stay. The graph-structure claim with CLMBR input is weak. The reserve expansion fits
exactly here: graded leak windows (`leak_days`) and forecasting inflation from label-free
network quantities, plus the remaining tasks, to power the hypertension result.
