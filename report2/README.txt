PROJECT 2 -- WHEN DOES A PATIENT NETWORK HELP, AND WHEN IS IT JUST LEAKING?
CIS 4930 / CAI 5155, Fall 2026. Authors: Sanjay Malla, Quade Leonard, Ian Stedham.

CONTENTS OF THIS FOLDER
  main.pdf           the report (compiled)
  main.tex, sections/, tables/, figures/, references.bib   LaTeX sources
  README.txt         this file

WHAT IS WHERE IN THE REPOSITORY (patient-graph-lab/ehrshot-patient-graphs)
  src/ehrgraph/                 package: data loading, graph building, models, training
  src/ehrgraph/gnn/models.py    GCN, GraphSAGE, GAT, SGC, MLP, and the proposed TR-SAGE
  src/ehrgraph/gnn/train.py     training, including early stopping (fit_early_stop)
  scripts/phase10_requirements.py   model comparison, ablations, feature sets (early stopping, 5 seeds; parts 0-11)
  scripts/phase11_extra.py          edge weights, patient-subset scale, comorbidity and structural features, bipartite graph
  scripts/analyze_requirements.py   tables and figures (ROC/PR, curves, confusion, subgroups)
  scripts/cloud/runner.py           pre-registered 20-seed run (run on a temporary Colab GPU)
  scripts/phase9_official_splits.py check on Stanford's official few-shot splits
  scripts/build_cloud_bundle.py     builds the derived node, link and feature arrays
  scripts/make_report_tables.py, make_report_figures.py   report tables and figures
  docs/project2-analysis-plan.md    analysis plan committed before the confirmatory run
  results/aggregate/            summary tables (req_*.csv, cloud_*.csv); no per-patient rows
  notebooks/                    numbered notebooks; executed copies in notebooks/executed/

HOW TO REPRODUCE (needs your own approved EHRSHOT copy in data/omop/ and the CLMBR file)
  1. uv sync
  2. uv run python scripts/build_cloud_bundle.py          (node, link and feature arrays; thresholds below)
  3. for i in 0 1 2 3 4 5 6 7 8 9 10 11; do uv run python scripts/phase10_requirements.py $i; done
  3b. for i in 0 1 2 3 4 5 6 7 8 9 10 11; do uv run python scripts/phase11_extra.py $i; done
  4. uv run python scripts/analyze_requirements.py && uv run python scripts/analyze_extra.py && uv run python scripts/write_req_hyperparameters.py && uv run python scripts/make_report_tables.py
  5. cd report2 && pdflatex main && bibtex main && pdflatex main && pdflatex main
Dependencies: Python 3.11, torch, torch_geometric, scikit-learn, scipy, networkx, pandas, matplotlib
(pinned in pyproject.toml / uv.lock). Tests: uv run pytest.

GRAPH CONSTRUCTION SETTINGS (data artifact record)
  node            one hospital stay at its prediction time
  features        CLMBR embedding at the prediction time reduced to 64 numbers (PCA);
                  64-number SVD of the TF-IDF diagnosis vector; age and sex (optional)
  edges           mutual 10-nearest neighbours, cosine similarity of TF-IDF diagnosis vectors,
                  diagnoses recorded before each stay's own prediction time (honest network)
  time-respecting honest links kept only from the earlier stay to the later stay (ties kept)
  random          degree-preserving rewiring, 5 x edges swaps, new rewiring per seed
  splits          patient-grouped; fixed 20% test patients (seed 0); development folds by seed 0-4
  training        Adam lr 0.01, 2 layers, 64 hidden, full batch, early stopping on validation AUROC (patience 25)
  seeds           0-4 (model comparison, ablations); 0-19 (pre-registered run)

DATA ARTIFACTS
  The node, link and feature arrays are patient-level data and cannot be redistributed under the
  EHRSHOT data-use terms, so they are not in the repository. They are rebuilt locally in step 2
  (stored in data/cloud_bundle/, git-ignored). Hyperparameter records: results/aggregate/req_hyperparameters.csv.
  Training logs and per-epoch curves are written to results/req/ (local) and results/cloud/ (local).

DATA HANDLING
  Patient-level files stay on the owner's machine. The pre-registered run used a temporary Colab
  runtime with derived arrays only, no Drive, deleted afterwards (see DATA_ACCESS and the progress log).
