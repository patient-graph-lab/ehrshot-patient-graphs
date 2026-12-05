# Cloud run plan (Colab, A100), revision 2

Status: **reviewed (Opus), revised 2026-12-02**. Governs one temporary GPU session. Data rules: `DATA_ACCESS.md`, "Temporary cloud compute". Statistics: `project2-analysis-plan.md` (committed first).

## Why a GPU

Training here is slow (one CPU core per job, 3 to 100 seconds per training, and the laptop suspends). The planned work is about 8,000 small full-batch trainings on graphs of 3.5k and 7k stays. On a GPU each takes roughly 0.3 to 2 seconds, so everything fits in one session of 1 to 2 hours. Analysis and writing stay on the laptop.

## What is uploaded (data minimisation)

Derived arrays only, built locally by `scripts/build_cloud_bundle.py`. **No raw tables, no ids, no dates, no sex or ethnicity, no patient numbers, no calendar years.** Stays are rows `0..n-1`; each stay has only an integer **rank of its prediction time** (to build time-respecting links).

Per task (`guo_los`, `new_hypertension`): outcome `y`; `trank`; the fixed test rows; development folds for seeds 0 to 4; features `dx_honest`, `dx_leaky`, three dx windows (30, 90, 365 days), `clmbr` (full width, for a narrow check), `clmbr64`, `clmbr64_dev` (PCA refit on development stays only); the primary honest, cheating and random links plus the 11 variants (link positions as int32 plus a same-patient flag); the **inductive graphs** built locally from development stays only (mutual 10-NN among development stays, and each test stay's 10 nearest development stays); the **leak-window graphs** (0, 30, 90, 365 days). Every file has a SHA-256 in `manifest.json`, checked on the runtime first. The code (`ehrgraph/gnn/{models,train,fewshot}.py` and `runner.py`) is a separate small zip with no data.

## Networks derived from the honest links in the runner

`honest_tr` (links carry information only from the earlier stay to the later), `honest_xp` (cross-patient only), `random` (honest rewired, a new rewiring **per seed**). See the analysis plan for why.

## Jobs, in order; each writes its own CSV and is downloaded before the next starts

1. **J0 check.** Hashes, GPU model, library versions, and a smoke test: logistic regression within 0.005 AUROC and GraphSAGE within 0.03 of the laptop's CPU reference (different random generators on CPU and GPU make an exact match impossible; a second GPU run of the same cell measures the GPU's own variation, which is reported).
2. **J1 tuning.** Logistic regression, SGC, MLP, GCN, GraphSAGE on the honest network, development-fold validation, both tasks and inputs, at **20 per class and all labels**; the configuration with the best mean of the two is frozen in `hparams.json`. Grid-edge rule in the analysis plan.
3. **J2a primary block, 20 seeds.** Test set, CLMBR 64: `honest`, `honest_tr`, `honest_xp`, `random` × GraphSAGE, GCN; MLP once; budgets 5, 10, 20, 50 per class and all; both tasks.
4. **J2b confirmatory block, 5 seeds.** Diagnosis summary 2×2 (features honest or leaky × links none, `honest_tr`, `cheating`) for MLP, GraphSAGE, GCN; `cheating` on CLMBR; SGC; label propagation once per network; the 769-wide CLMBR for logistic regression, MLP and GraphSAGE on `honest` and `random` at 20 and all.
5. **J4 inductive.** The primary endpoint with the dev-only training graph and test stays attached at inference, GraphSAGE, GCN and MLP, 20 seeds at CLMBR 64 (refit on development stays).
6. **J5 dose-response.** The leak windows (0, 30, 90, 365 days, all) with CLMBR 64 (links only) and with the matching window of the diagnosis summary (links and features), GraphSAGE and MLP, 20 and all labels, development folds, 5 seeds.
7. **J3 variant sweep (last).** The 11 graph variants × honest, cheating, random, GraphSAGE and the MLP twin at 20 and all, development folds, 3 seeds.

Counts: about 1,000 + 2,600 + 600 + 400 + 1,200 trainings plus tuning (about 2,900) — GPU time about 1.5 to 2.5 hours at 1 to 1.5 s each.

## Verification before trusting any output

- Input hashes match the manifest; output hashes match after download; `torch.cuda.is_available()` and the GPU name are logged.
- Row counts equal the expected grid; no NaN AUROC.
- Sanity: logistic regression and MLP are identical across network conditions; label propagation on `random` is about 0.5; blood pressure leaky-minus-honest for the MLP is about +0.19 (reproduces notebook 19); `honest` and `random` agree with the earlier development-fold results to within noise.
- Asserts (in the runner): every labelled draw is a subset of the development pool and identical across models within a (seed, budget); no test row is in a training or scaling set; in J4 no training-time link touches a test row.

## Session management

1. Open Colab in the user's own signed-in Chrome, a new notebook, runtime **A100 GPU**. **Do not mount Drive.** Colab auto-saves a new notebook to Drive: the notebook holds only code, prints only aggregate progress lines, and its outputs are cleared before the end.
2. Upload the code zip and the bundle parts (the upload tool takes about 10 MB per call), verify hashes.
3. Run J0 first; stop if it fails. Run the jobs one at a time; after each, a cell zips its outputs, prints the SHA-256, and triggers a browser download to the laptop. Verify the hash on arrival.
4. Keep the tab open and active. Poll the printed log, do not guess.
5. **End:** all outputs verified on the laptop; delete `/content` contents; **Runtime, Disconnect and delete runtime**; open Manage sessions and confirm none is active; close the tab; move the code-only notebook to Drive's trash and tell the user; log it in `docs/progress-log.md`.

## Failure handling

Upload or hash fails: re-upload that part. A job errors: fix and rerun that job only. Session dies: the job reruns from its start (jobs are short; earlier outputs are already local). Another GPU than an A100: proceed and report the speed. Colab unusable: fall back to the laptop, primary block first.
