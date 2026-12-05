"""LaTeX tables for report2, generated from results/aggregate/*.csv (no hand-copied numbers)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AGG = Path("results/aggregate")
OUT = Path("report2/tables")
T = ["guo_los", "new_hypertension"]
NAME = {
    "lr": "Logistic regression",
    "mlp": "MLP (no links)",
    "gcn": "GCN",
    "sage": "GraphSAGE",
    "gat": "GAT",
    "trsage": "TR-SAGE (ours)",
    "trsage_nogate": "TR-SAGE, no gate",
    "trsage_nodecay": "TR-SAGE, no decay",
}
NET = {
    "none": "none",
    "honest": "honest",
    "honest_tr": "time-resp.",
    "random": "random",
    "random_tr": "random (t-r)",
}
d = pd.read_csv(AGG / "req_results.csv")
if (AGG / "req_extra.csv").exists():
    d = pd.concat([d, pd.read_csv(AGG / "req_extra.csv")], ignore_index=True)


def val(task, cond, var, metric):
    r = d[
        (d.task == task) & (d.condition == cond) & (d.graph_variant == var) & (d.metric == metric)
    ]
    return None if r.empty else r.iloc[0]


def cell(task, var, cond="req_main", ci=True):
    a, s = val(task, cond, var, "auroc"), val(task, cond, var, "auroc_sd")
    if a is None:
        return "--"
    t = f"{a.value:.3f} $\\pm$ {s.value:.3f}"
    return t + (f" [{a.ci_low:.3f}, {a.ci_high:.3f}]" if ci and pd.notna(a.ci_low) else "")


def ap(task, var, cond="req_main"):
    a, s = val(task, cond, var, "auprc"), val(task, cond, var, "auprc_sd")
    return "--" if a is None else f"{a.value:.3f} $\\pm$ {s.value:.3f}"


def write(name, text):
    (OUT / name).write_text(text)


# ---- main comparison
rows = [
    ("lr", "none"),
    ("mlp", "none"),
    ("gcn", "honest"),
    ("sage", "honest"),
    ("gat", "honest"),
    ("gcn", "honest_tr"),
    ("sage", "honest_tr"),
    ("gat", "honest_tr"),
    ("trsage", "honest_tr"),
]
L = [
    "\\begin{tabular}{@{}ll cc cc@{}}",
    "\\toprule",
    " & & \\multicolumn{2}{c}{Long stay} & \\multicolumn{2}{c}{Blood pressure} \\\\",
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
    "Model & Links & AUROC $\\pm$ sd & AUPRC $\\pm$ sd & AUROC $\\pm$ sd & AUPRC $\\pm$ sd \\\\",
    "\\midrule",
]
for m, n in rows:
    v = f"{m}|{n}|clmbr64|-"
    L.append(
        f"{NAME[m]} & {NET[n]} & "
        + " & ".join(f"{cell(t, v, ci=False)} & {ap(t, v)}" for t in T)
        + " \\\\"
    )
L += ["\\bottomrule", "\\end{tabular}"]
write("main.tex", "\n".join(L))

# ---- paired differences
names = [
    "GraphSAGE minus MLP (honest)",
    "GCN minus MLP (honest)",
    "GAT minus MLP (honest)",
    "GraphSAGE minus MLP (time-respecting)",
    "GCN minus MLP (time-respecting)",
    "GAT minus MLP (time-respecting)",
    "TR-SAGE minus MLP",
    "TR-SAGE minus GraphSAGE (time-respecting)",
    "TR-SAGE minus GCN (time-respecting)",
    "TR-SAGE minus GAT (time-respecting)",
    "TR-SAGE real minus random links",
    "GraphSAGE real minus random links",
    "GCN real minus random links",
    "GAT real minus random links",
]
APN = [
    "GraphSAGE minus MLP (honest)",
    "GCN minus MLP (honest)",
    "GAT minus MLP (honest)",
    "TR-SAGE minus MLP",
    "TR-SAGE minus GraphSAGE (honest)",
]
L = [
    "\\begin{tabular}{@{}l cc@{}}",
    "\\toprule",
    "Paired difference in AUROC (A minus B) & Long stay & Blood pressure \\\\",
    "\\midrule",
]
for n in names:
    cs = []
    for t in T:
        r = val(t, "req_paired", n, "auroc_difference")
        star = "$^{*}$" if (r.ci_low > 0 or r.ci_high < 0) else ""
        cs.append(f"{r.value:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]{star}")
    L.append(f"{n} & {cs[0]} & {cs[1]} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("paired.tex", "\n".join(L))


L = [
    "\\begin{tabular}{@{}l cc@{}}",
    "\\toprule",
    "AUPRC difference (A minus B) & Long stay & Blood pressure \\\\",
    "\\midrule",
]
for n in APN:
    cs = []
    for t in T:
        r = val(t, "req_paired", n, "auprc_difference")
        star = "$^{*}$" if (r.ci_low > 0 or r.ci_high < 0) else ""
        cs.append(f"{r.value:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]{star}")
    L.append(f"{n} & {cs[0]} & {cs[1]} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("paired_auprc.tex", "\n".join(L))


# ---- ablations
def ab(task, model, net, tag, inp="clmbr64"):
    cond = "req_ablation" if tag else ("req_main" if inp == "clmbr64" else "req_features")
    v = f"{model}|{net}|{inp}|{tag or '-'}"
    a = val(task, cond, v, "auroc")
    s = val(task, cond, v, "auroc_sd")
    return "--" if a is None else f"{a.value:.3f} $\\pm$ {s.value:.3f}"


blocks = [
    (
        "Depth (layers)",
        [
            ("GraphSAGE", "sage", "honest", "layers1", "1"),
            ("GraphSAGE", "sage", "honest", "", "2"),
            ("GraphSAGE", "sage", "honest", "layers3", "3"),
            ("GCN", "gcn", "honest", "layers1", "1"),
            ("GCN", "gcn", "honest", "", "2"),
            ("GCN", "gcn", "honest", "layers3", "3"),
        ],
    ),
    (
        "Aggregator",
        [
            ("GraphSAGE", "sage", "honest", "", "mean"),
            ("GraphSAGE", "sage", "honest", "aggr_max", "max"),
            ("GraphSAGE", "sage", "honest", "aggr_sum", "sum"),
        ],
    ),
    (
        "Attention heads",
        [
            ("GAT", "gat", "honest", "heads1", "1"),
            ("GAT", "gat", "honest", "heads2", "2"),
            ("GAT", "gat", "honest", "", "4"),
            ("GAT", "gat", "honest", "heads8", "8"),
        ],
    ),
    (
        "TR-SAGE parts",
        [
            ("TR-SAGE", "trsage", "honest_tr", "", "full"),
            ("TR-SAGE", "trsage_nogate", "honest_tr", "nogate", "no gate"),
            ("TR-SAGE", "trsage_nodecay", "honest_tr", "nodecay", "no recency decay"),
        ],
    ),
]
L = [
    "\\begin{tabular}{@{}ll cc@{}}",
    "\\toprule",
    "Factor & Setting & Long stay & Blood pressure \\\\",
    "\\midrule",
]
for title, items in blocks:
    for i, (lab, m, n, tag, setting) in enumerate(items):
        L.append(
            f"{title if i == 0 else ''} & {lab} {setting} & "
            + " & ".join(ab(t, m, n, tag) for t in T)
            + " \\\\"
        )
    L.append("\\midrule")
L[-1] = "\\bottomrule"
L.append("\\end{tabular}")
write("ablation_model.tex", "\n".join(L))

# ---- features
feat = [
    ("clmbr64", "CLMBR (64)"),
    ("dx_honest", "Diagnoses only"),
    ("dx_demo", "Diagnoses + age, sex"),
    ("dx_ctx", "Diagnoses + age, sex, prior use"),
    ("dx_clmbr", "Diagnoses + CLMBR"),
    ("dx_comorb", "Diagnoses + comorbidity count"),
    ("dx_struct", "Diagnoses + degree, PageRank (dev. graph)"),
    ("clmbr64_dev", "CLMBR, PCA on dev. only"),
]
mods = [("lr", "none"), ("mlp", "none"), ("sage", "honest"), ("trsage", "honest_tr")]
L = [
    "\\begin{tabular}{@{}l cccc cccc@{}}",
    "\\toprule",
    " & \\multicolumn{4}{c}{Long stay} & \\multicolumn{4}{c}{Blood pressure} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
    "Input & LR & MLP & SAGE & TR-S. & LR & MLP & SAGE & TR-S. \\\\",
    "\\midrule",
]
for inp, lab in feat:
    cells = []
    for t in T:
        for m, n in mods:
            a = val(
                t, "req_main" if inp == "clmbr64" else "req_features", f"{m}|{n}|{inp}|-", "auroc"
            )
            cells.append("--" if a is None else f"{a.value:.3f}")
    L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("features.tex", "\n".join(L))

# ---- subgroups
mods = [("mlp", "none"), ("sage", "honest"), ("gat", "honest"), ("trsage", "honest_tr")]
L = [
    "\\begin{tabular}{@{}l lrr cccc@{}}",
    "\\toprule",
    "Task & Group & Pat. & Pos. & MLP & SAGE & GAT & TR-S. \\\\",
    "\\midrule",
]
for t, tn in zip(T, ["Long stay", "Blood pr."], strict=True):
    sub = d[(d.task == t) & (d.condition == "req_subgroup_size") & (d.metric == "n_patients")]
    first = True
    for g in sub.graph_variant:
        pos = d[
            (d.task == t)
            & (d.condition == "req_subgroup_size")
            & (d.graph_variant == g)
            & (d.metric == "n_positive")
        ].value.iloc[0]
        pat = sub[sub.graph_variant == g].value.iloc[0]
        cs = []
        for m, n in mods:
            a = val(t, "req_subgroup", f"{m}|{n}|{g}", "auroc")
            cs.append("n/a" if a is None else f"{a.value:.3f}")
        L.append(
            f"{tn if first else ''} & {g.replace('<', '$<$').replace('>', '$>$')} & {int(pat)} & {int(pos)} & "
            + " & ".join(cs)
            + " \\\\"
        )
        first = False
    L.append("\\midrule")
L[-1] = "\\bottomrule"
L.append("\\end{tabular}")
write("subgroups.tex", "\n".join(L))
print("tables written")


# ---- weighting, scale, bipartite (phase 11)
def cell2(task, cond, var):
    a, sd = val(task, cond, var, "auroc"), val(task, cond, var, "auroc_sd")
    return "--" if a is None else f"{a.value:.3f} $\\pm$ {sd.value:.3f}"


L = [
    "\\begin{tabular}{@{}ll cc@{}}",
    "\\toprule",
    "Model, links & Edge weights & Long stay & Blood pressure \\\\",
    "\\midrule",
]
for m, n, lab in (
    ("gcn", "honest", "GCN, honest"),
    ("gcn", "honest_tr", "GCN, time-resp."),
    ("trsage", "honest_tr", "TR-SAGE, time-resp."),
):
    for w, wl in (("unweighted", "none (1)"), ("cosine", "cosine")):
        v = f"{m}|{n}|clmbr64|{w}"
        L.append(f"{lab} & {wl} & " + " & ".join(cell2(t, "req_weight", v) for t in T) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("extra_weight.tex", "\n".join(L))

L = [
    "\\begin{tabular}{@{}l cccc cccc@{}}",
    "\\toprule",
    " & \\multicolumn{4}{c}{Long stay} & \\multicolumn{4}{c}{Blood pressure} \\\\",
    "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
    "Patients kept & MLP & GCN & SAGE & TR-S. & MLP & GCN & SAGE & TR-S. \\\\",
    "\\midrule",
]
for tag, lab in (("frac0.25", "25\\%"), ("frac0.5", "50\\%"), (None, "100\\%")):
    cs = []
    for t in T:
        for m, n in (
            ("mlp", "none"),
            ("gcn", "honest"),
            ("sage", "honest"),
            ("trsage", "honest_tr"),
        ):
            r = (
                val(t, "req_scale", f"{m}|{n}|clmbr64|{tag}", "auroc")
                if tag
                else val(t, "req_main", f"{m}|{n}|clmbr64|-", "auroc")
            )
            cs.append("--" if r is None else f"{r.value:.3f}")
    L.append(f"{lab} & " + " & ".join(cs) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
write("extra_scale.tex", "\n".join(L))

L = [
    "\\begin{tabular}{@{}l cc@{}}",
    "\\toprule",
    "Graph (CLMBR input) & Long stay & Blood pressure \\\\",
    "\\midrule",
]
for m, ml in (("sage", "GraphSAGE"), ("gcn", "GCN")):
    L.append(
        f"{ml}, stay--stay links (honest) & "
        + " & ".join(cell(t, f"{m}|honest|clmbr64|-", ci=False) for t in T)
        + " \\\\"
    )
    L.append(
        f"{ml}, bipartite stay--diagnosis & "
        + " & ".join(cell2(t, "req_bipartite", f"{m}|bipartite|bip|bipartite") for t in T)
        + " \\\\"
    )
L += ["\\bottomrule", "\\end{tabular}"]
write("extra_bip.tex", "\n".join(L))
print("extra tables written")
