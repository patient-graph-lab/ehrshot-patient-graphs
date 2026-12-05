# Notebooks

Notebooks 01 to 06 (network analysis) are meant to be run in order; 18 and 19 (prediction) come after the training scripts below. They run on your own computer and read the course data from `data/omop/`.

| # | Notebook | What it does | Run time |
|---|---|---|---|
| 01 | `01_data_and_labels` | What's in the tables, the two questions, how the labels are built, the no-peeking rule, and the 2015 ICD-9 to ICD-10 code switch | ~1 min |
| 02 | `02_long_stay_networks` | Honest, cheating, and random networks for long hospital stays | ~3 min |
| 03 | `03_high_blood_pressure_networks` | The same three networks for new high blood pressure | ~2 min |
| 04 | `04_disease_trajectories` | Which diseases follow which within a year, a Girvan-Newman family tree, and why billing codes split in 2015 | ~1 min |
| 05 | `05_spreading_and_partitioning` | An SIR epidemic model and cascades on the networks, plus spectral partitioning vs. Leiden | ~2 min |
| 06 | `06_wrap_up` | Both questions side by side, plus a check that the 2015 code switch isn't behind the results | ~2 min |

### Prediction notebooks (Project 2)

These read the per-fold scores the training scripts write locally to `results/phase5/` and `results/phase6/` (never committed). Finished copies with outputs are in `notebooks/executed/`, so you can read them on GitHub without any data. Summary tables are in `results/aggregate/prediction_*.csv`.

| # | Notebook | What it does | Needs |
|---|---|---|---|
| 18 | `18_models_on_saved_inputs` | Five models on the saved inputs: best input, does cheating show up, honest vs random network, held-out test | `scripts/phase4_models.py`, `seeded_run.py`, `final_test.py` |
| 19 | `19_few_shot` | The same models with only 5 to 50 labelled stays per class, and a no-links MLP twin of every network model (CLMBR cut to 64 numbers) | `scripts/phase6_fewshot.py` (about 3 hours on 8 CPU cores) |

| 20 | `20_cloud_results` | The confirmatory run on a temporary GPU: primary endpoint, time-respecting vs standard honest networks, random-network controls, routes of leakage, dose-response, homophily, the inductive check | `results/cloud/analysis/` (from `scripts/analyze_cloud*.py`) |
| 21 | `21_subgroups` | The key contrasts within sex and ethnicity groups of the test patients, with the difference between groups | `results/cloud/analysis/strata.csv` (from `scripts/analyze_strata.py`) |

Numbers 11 to 17 (node2vec tuning, node features, linear baselines, GraphSAGE, GAT, GCN, comparison) are on the `node-embeddings` branch; they use a different set of saved inputs (`gnn_inputs_<task>.pt`), so their numbers are not directly comparable with 18 and 19 until the two pipelines are merged.

## How to run

Run `uv run jupyter lab` from the repo root (or open the notebook in VS Code), then run it top to bottom. Every notebook starts with the same two lines:

```python
from ehrgraph.project import setup

p = setup()
```

`setup()` finds the data in `data/omop/` automatically. If your data lives somewhere else, set `EHRSHOT_TRIMMED_ROOT` to that folder first.

## Where results go

Summary CSVs go to `results/aggregate/` and figures go to `results/aggregate/figures/`. Never patient-level rows. Notebooks save results with `write_aggregate` from `ehrgraph.eval.aggregate`, which refuses patient-identifying columns.

## Publishing a finished copy

Notebooks in this folder are saved without outputs. To share a finished copy with outputs, run:

```bash
uv run python scripts/publish_executed.py notebooks/02_long_stay_networks.ipynb
```

That checks every output against the real patient IDs first, and only then saves the copy to `notebooks/executed/`.
