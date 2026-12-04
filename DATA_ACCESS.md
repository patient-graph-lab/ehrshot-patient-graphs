# Data access

This repository contains no patient data: only code, summary numbers and figures. `.gitignore`, pre-commit hooks and the `data-guard` CI check enforce this.

## The dataset

We use the course's trimmed OMOP tables, a subset of Stanford's EHRSHOT dataset (Wornow et al., NeurIPS 2023, [arXiv:2307.02028](https://arxiv.org/abs/2307.02028)). Our outcome definitions follow the EHRSHOT benchmark.

## Rules

1. **Get your own access.** Each team member needs their own approved copy through the course. Repository access does not give anyone rights to the data.
2. **Never share data files**, not even with teammates.
3. **Keep the data on your own computer**, in `data/omop/` (gitignored). No cloud drives and no shared folders. The one exception is temporary compute, described next.
4. **Publish summaries only.** Only these may be committed:
   - code;
   - notebooks with outputs stripped;
   - summary tables in `results/aggregate/` (one row per measurement, never one row per patient);
   - figures made from those summaries.
5. **No small groups.** Don't publish any group of fewer than about 20 patients.

## Executed notebooks

Copies with outputs live in `notebooks/executed/`. They are added only through `scripts/publish_executed.py`. That script checks every output against the real patient IDs on your machine and removes local paths before saving. CI runs the same scan again on every pull request.

Questions about these rules? Ask the team before going ahead.

## Temporary cloud compute (approved 2026-12-02)

Project data, **including data from a full-release copy and the CLMBR fingerprints**, may be loaded into a **temporary containerized compute session** (for example a Google Colab GPU runtime) to run training faster, **as long as no copy is kept afterwards**. A **cloud drive is still not allowed**. The conditions:

1. **A temporary container, nothing persistent.** Do not mount Google Drive or any other drive, do not keep the data in a shared folder, and do not save a notebook with data in its outputs. Everything lives on the runtime's own disk.
2. **Upload the minimum.** Prefer derived arrays (feature matrices, link positions, labels, anonymous patient-group numbers) to raw tables. Training needs no patient identifiers, so leave them out. This is a recommendation to keep the exposure small, not a limit on what is permitted.
3. **Nothing is kept.** When the work is done, delete the uploaded files, then delete the runtime (in Colab: Runtime, Disconnect and delete runtime, and check Manage sessions shows nothing active). No copy of the data is maintained in the cloud.
4. **Bring back results only.** Download score tables and, if needed, per-stay scores to the team member's own machine. Per-stay scores stay local (`results/per_patient/`, gitignored), exactly like the data itself. Rules 2, 4 and 5 above are unchanged.
5. **Log it.** Add a line to `docs/progress-log.md` saying what was run in the cloud, with what data, and when the session was ended.

Approval: given by Jason Fries (EHRSHOT dataset author), as reported by Sanjay Malla on 2026-12-02. *A link to the written approval (message or email) is still to be added* so a teammate can see it. If your own signed data-use terms or encryption attestation say otherwise, they take priority, so check them before using a cloud session.

Everything else in this file still applies, in particular rules 1, 2, 4 and 5.

## CLMBR fingerprints for the trimmed data

The trimmed tables carry no CLMBR fingerprints. If you have your OWN approved
copy of the full EHRSHOT release, `scripts/export_clmbr_for_trimmed.py` writes
the fingerprints for this project's stays into `data/clmbr/clmbr_features.pkl`,
in the same format as the release file, so the trimmed pipeline can use them.

That file is patient-level data derived from the full release. Keep it on your
own machine, never commit it (it is gitignored and the data-guard hook blocks
it) and never send it to a teammate who has not been approved for the full
release themselves. Each person generates their own copy. The one exception is
the temporary containerized compute session described above, which the owner of
the copy may use and must clear afterwards.
