"""Cloud runner: the jobs of docs/cloud-run-plan.md on the uploaded derived arrays.

Runs on a Colab GPU (or any CPU, slowly). Needs numpy, pandas, networkx, scikit-learn, torch and
torch_geometric, plus ehrgraph/gnn/{models,train,fewshot}.py from code.zip. It never sees a raw
table, a person id, a date, a sex or an ethnicity. Jobs:

  J0  check          hashes, environment, smoke test against the laptop's CPU numbers
  J1  tuning         each model's grid on the honest network, development validation, 2 budgets
  J2a primary block  test set, CLMBR 64, honest / time-respecting / cross-patient / random, 20 seeds
  J2b confirmatory   diagnosis-summary 2x2, cheating links, SGC, label propagation, wide CLMBR
  J4  inductive      primary endpoint with the training graph built from development stays only
  J5  dose-response  leak windows 0, 30, 90, 365 days, all
  J3  variants       11 graph variants, GraphSAGE vs the MLP twin

Each job appends to its CSV after every unit of work, so a dropped session loses at most one unit.
Networks derived here from the honest links (docs/project2-analysis-plan.md explains why):
  honest_tr  a link carries information only from the earlier stay to the later one
  honest_xp  cross-patient links only
  random     honest rewired degree-preservingly, a NEW rewiring for every seed
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

SEEDS_20 = tuple(range(20))
SEEDS_5 = tuple(range(5))
BUDGETS = (5, 10, 20, 50, 0)  # labelled stays per class; 0 = every training label
TASKS = ("guo_los", "new_hypertension")
MODELS = ("lr", "sgc", "mlp", "gcn", "sage")

GRIDS = {  # epochs stay at 150 and are not tuned
    "lr": {"lr": [1e-3, 1e-2], "weight_decay": [0.0, 5e-4, 5e-3, 5e-2]},
    "sgc": {"lr": [1e-3, 1e-2], "weight_decay": [0.0, 5e-4, 5e-3, 5e-2]},
    **{
        m: {
            "hidden": [32, 64],
            "dropout": [0.2, 0.5],
            "lr": [1e-3, 1e-2],
            "weight_decay": [0.0, 5e-4],
        }
        for m in ("mlp", "gcn", "sage")
    },
}
#: every hyperparameter column, so rows of different models share one CSV header
HP_COLS = ("hidden", "dropout", "lr", "weight_decay")
#: one extra step per axis, used once if the best value sits on a grid edge (analysis plan)
EXTEND = {"lr": (3e-4, 3e-2), "weight_decay": (5e-5, 5e-1)}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Data:
    """The uploaded bundle: hash-checked, chunks re-joined."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        for part in self.manifest["parts"]:
            if sha256(self.root / part["file"]) != part["sha256"]:
                raise RuntimeError(f"hash mismatch for {part['file']}: re-upload that part")
        chunks: dict[str, list] = {}
        for part in self.manifest["parts"]:
            z = np.load(self.root / part["file"])
            for key in z.files:
                base, _, idx = key.replace("__", "|").partition("#")
                chunks.setdefault(base, []).append((int(idx) if idx else 0, z[key]))
        self.a = {
            b: np.concatenate([c for _, c in sorted(v, key=lambda t: t[0])])
            if len(v) > 1
            else v[0][1]
            for b, v in chunks.items()
        }
        self.info = self.manifest["info"]
        self._rw: dict = {}

    def get(self, task: str, name: str) -> np.ndarray:
        return self.a[f"{task}|{name}"]

    def raw(self, task: str, variant: str, cond: str) -> np.ndarray:
        return self.a[f"{task}|g|{variant}|{cond}"].astype(np.int64)

    def folds(self, task: str, seed: int):
        return [
            (self.get(task, f"tr_{seed}_{k}"), self.get(task, f"va_{seed}_{k}")) for k in range(5)
        ]

    def dev(self, task: str) -> np.ndarray:
        return np.setdiff1d(np.arange(len(self.get(task, "y"))), self.get(task, "test"))

    def tr(self, task: str, ei: np.ndarray) -> np.ndarray:
        """Time-respecting: keep a link only if its source is not later than its target."""
        t = self.get(task, "trank")
        return ei[:, t[ei[0]] <= t[ei[1]]]

    def rewired(self, task: str, seed: int) -> np.ndarray:
        """The honest network rewired degree-preservingly; a new rewiring per seed."""
        if (task, seed) not in self._rw:
            ei = self.raw(task, "primary", "honest")
            und = ei[:, ei[0] < ei[1]]
            n_edges = und.shape[1]  # NOT len(und): that is 2, the number of rows
            g = nx.Graph()
            g.add_nodes_from(range(len(self.get(task, "y"))))
            g.add_edges_from(und.T.tolist())
            nx.double_edge_swap(g, nswap=5 * n_edges, max_tries=100 * 5 * n_edges, seed=seed)
            e = np.array(g.edges(), dtype=np.int64).reshape(-1, 2)
            before = {tuple(sorted(x)) for x in und.T.tolist()}
            after = {tuple(sorted(x)) for x in e.tolist()}
            shared = len(before & after) / len(before)
            assert shared < 0.1, f"rewiring left {shared:.0%} of the links unchanged"
            self._rw[(task, seed)] = np.vstack([np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]])
        return self._rw[(task, seed)]

    def net(self, task: str, name: str, seed: int = 0) -> np.ndarray:
        if name == "honest":
            return self.raw(task, "primary", "honest")
        if name == "honest_tr":
            return self.tr(task, self.raw(task, "primary", "honest"))
        if name == "honest_xp":
            same = self.get(task, "g|primary|honest|sp")
            return self.raw(task, "primary", "honest")[:, same == 0]
        if name == "cheating":
            return self.raw(task, "primary", "leaky")
        if name == "cheating_tr":
            return self.tr(task, self.raw(task, "primary", "leaky"))
        if name == "random":
            return self.rewired(task, seed)
        if name == "random_tr":
            return self.tr(task, self.rewired(task, seed))
        raise KeyError(name)


def mods():
    from ehrgraph.gnn import fewshot, train  # noqa: PLC0415

    return train, fewshot


def append(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def draw(fewshot, y, pool, k, seed):
    """The labelled stays: identical for every model and network within (seed, k)."""
    if k == 0:
        return np.sort(np.asarray(pool))
    return fewshot.sample_k_shot(y, pool, k, seed=seed * 1000 + k)


def check_sub(sub, pool, test=None):
    assert set(sub.tolist()) <= set(np.asarray(pool).tolist()), "labelled stays outside the pool"
    if test is not None:
        assert not set(sub.tolist()) & set(np.asarray(test).tolist()), "test row in training"


# --------------------------------------------------------------------------------------- J0
def j0(data: Data, out: Path) -> dict:
    import torch  # noqa: PLC0415

    train, _ = mods()
    env = {
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    try:
        import torch_geometric  # noqa: PLC0415

        env["pyg"] = torch_geometric.__version__
    except ImportError:
        env["pyg"] = "missing"
    t = TASKS[0]
    y = data.get(t, "y")
    tr, va = data.folds(t, 0)[0]
    sub = np.sort(
        tr
    )  # every training label: stable, so the comparison with the laptop means something
    x, ei = data.get(t, "clmbr64"), data.raw(t, "primary", "honest")
    res, secs = {}, {}
    for m in ("lr", "mlp", "gcn", "gcn", "sage"):
        t0 = time.time()
        s = train.fit_predict(m, x, y, ei, sub, 0, scale_idx=tr)
        key = m if m not in res else m + "_repeat"
        secs[key] = round(time.time() - t0, 2)
        res[key] = train.metrics(y[va], s[va], float(y[sub].mean()))["auroc"]
    ref = data.info[t]
    env |= {
        "auroc": res,
        "seconds_per_training": secs,
        "lr_vs_laptop": abs(res["lr"] - ref["smoke_ref_lr"]),
        "gcn_vs_laptop": abs(res["gcn"] - ref["smoke_ref_gcn"]),
        "gpu_repeat_difference_gcn": abs(res["gcn"] - res["gcn_repeat"]),
    }
    env["ok"] = bool(env["lr_vs_laptop"] < 0.005 and env["gcn_vs_laptop"] < 0.03 and env["cuda"])
    (out / "J0_env.json").write_text(json.dumps(env, indent=1))
    return env


# --------------------------------------------------------------------------------------- J1
def configs(model: str, grid: dict | None = None) -> list[dict]:
    g = grid or GRIDS[model]
    return [dict(zip(g, v, strict=True)) for v in itertools.product(*g.values())]


def j1(data: Data, out: Path, models=MODELS, grids=None, smoke=False) -> dict:
    train, fewshot = mods()
    path = out / "J1_tuning.csv"
    done = set()  # resumable: settings already in the CSV are not trained again
    if path.exists():
        for r in pd.read_csv(path).itertuples():
            done.add((r.model, r.task, r.input, *[float(getattr(r, c)) for c in GRIDS[r.model]]))
    for model in models:
        grid = (grids or GRIDS)[model]
        for task in TASKS[:1] if smoke else TASKS:
            y, ei = data.get(task, "y"), data.net(task, "honest")
            for inp in ("clmbr64", "dx_honest"):
                x = data.get(task, inp)
                for hp in configs(model, grid)[:2] if smoke else configs(model, grid):
                    if (model, task, inp, *[float(hp[c]) for c in GRIDS[model]]) in done:
                        continue
                    rows, t0 = [], time.time()
                    folds = data.folds(task, 0)
                    for k in (20, 0):
                        for fold, (tr, va) in enumerate(folds[:2] if smoke else folds):
                            sub = draw(fewshot, y, tr, k, fold)
                            s = train.fit_predict(model, x, y, ei, sub, 0, scale_idx=tr, hp=hp)
                            m = train.metrics(y[va], s[va], float(y[sub].mean()))
                            rows.append(
                                {
                                    "model": model,
                                    "task": task,
                                    "input": inp,
                                    "k": k,
                                    **{c: hp.get(c, np.nan) for c in HP_COLS},
                                    "fold": fold,
                                    **m,
                                }
                            )
                    append(path, rows)
                    print(
                        f"J1 {model:5s} {task:17s} {inp:9s} {hp} ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
    return select_hparams(path, out)


def select_hparams(path: Path, out: Path) -> dict:
    df = pd.read_csv(path).drop_duplicates()
    chosen, flags = {}, {}
    for model, g in df.groupby("model"):
        keys = list(GRIDS[model])
        per = g.groupby([*keys, "task", "input", "k"])["auroc"].mean().groupby(keys).mean()
        best = per.idxmax()
        best = best if isinstance(best, tuple) else (best,)
        chosen[model] = {
            k: (int(v) if k == "hidden" else float(v)) for k, v in zip(keys, best, strict=True)
        }
        flags[model] = {}
        for k in keys:
            vals = sorted(set(g[k]))
            if len(vals) > 1 and chosen[model][k] in (vals[0], vals[-1]) and k in EXTEND:
                flags[model][k] = "low" if chosen[model][k] == vals[0] else "high"
    result = {"hparams": chosen, "on_grid_edge": {m: f for m, f in flags.items() if f}}
    (out / "hparams.json").write_text(json.dumps(result, indent=1))
    return result


def extended_grids(flags: dict) -> dict:
    """One extra step on each flagged axis, for the models whose best value sat on an edge."""
    grids = {}
    for model, axes in flags.items():
        g = {k: list(v) for k, v in GRIDS[model].items()}
        for k, side in axes.items():
            lo, hi = EXTEND[k]
            g[k] = sorted({*g[k], lo if side == "low" else hi})
        grids[model] = g
    return grids


# --------------------------------------------------------------------------------------- J2
class Scorer:
    """Trains one cell on the labelled stays and scores the test rows; keeps the scores."""

    def __init__(self, data, task, hp, out_csv):
        self.train, self.fewshot = mods()
        self.d, self.task, self.hp = data, task, hp
        self.y, self.test, self.dev = data.get(task, "y"), data.get(task, "test"), data.dev(task)
        self.path, self.scores, self.rows = out_csv, {}, []

    def start(self, k, seed):
        self.k, self.seed = k, seed
        self.sub = draw(self.fewshot, self.y, self.dev, k, seed)
        check_sub(self.sub, self.dev, self.test)

    def run(self, model, x, ei, tags: dict, eval_ei=None):
        if x is None:
            x = np.zeros((len(self.y), 1), "float32")
        s = self.train.fit_predict(
            model,
            x,
            self.y,
            ei,
            self.sub,
            self.seed,
            scale_idx=self.dev,
            hp=self.hp.get(model),
            eval_edge_index=eval_ei,
        )
        m = self.train.metrics(self.y[self.test], s[self.test], float(self.y[self.sub].mean()))
        self.rows.append(
            {
                "task": self.task,
                "model": model,
                "k": self.k,
                "seed": self.seed,
                "n_labelled": len(self.sub),
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                **tags,
            }
        )
        key = "|".join([self.task, model, str(self.k), str(self.seed), *map(str, tags.values())])
        self.scores[key] = s[self.test].astype(np.float16)

    def flush(self, label):
        append(self.path, self.rows)
        print(
            f"{label} {self.task:17s} seed {self.seed} k {self.k:>2d}: {len(self.rows)} cells",
            flush=True,
        )
        self.rows = []


def save_scores(scorers, out: Path, name: str):
    allscores = {k.replace("|", "__"): v for s in scorers for k, v in s.scores.items()}
    np.savez_compressed(out / f"{name}_scores.npz", **allscores)


def j2a(data: Data, out: Path, hp: dict, seeds=SEEDS_20, budgets=BUDGETS, tasks=TASKS) -> None:
    """Primary block: CLMBR 64; networks honest / honest_tr / honest_xp / random / random_tr."""
    scorers = []
    for task in tasks:
        sc = Scorer(data, task, hp, out / "J2a_primary.csv")
        scorers.append(sc)
        x = data.get(task, "clmbr64")
        for seed in seeds:
            names = ("honest", "honest_tr", "honest_xp", "random", "random_tr")
            nets = {n: data.net(task, n, seed) for n in names}
            for k in budgets:
                sc.start(k, seed)
                sc.run("mlp", x, nets["honest"], {"net": "none", "input": "clmbr64"})
                for n, ei in nets.items():
                    for model in ("sage", "gcn"):
                        sc.run(model, x, ei, {"net": n, "input": "clmbr64"})
                sc.flush("J2a")
        save_scores(scorers, out, "J2a")


def j2b(data: Data, out: Path, hp: dict, seeds=SEEDS_5, budgets=BUDGETS, tasks=TASKS) -> None:
    """Confirmatory block, 5 seeds."""
    scorers = []
    for task in tasks:
        sc = Scorer(data, task, hp, out / "J2b_confirmatory.csv")
        scorers.append(sc)
        for seed in seeds:
            names = ("honest_tr", "cheating", "cheating_tr", "random_tr")
            nets = {n: data.net(task, n, seed) for n in names}
            for k in budgets:
                sc.start(k, seed)
                # diagnosis summary: features (honest, leaky) x links (none, honest_tr, cheating)
                for feat in ("honest", "leaky"):
                    x = data.get(task, f"dx_{feat}")
                    for model in ("lr", "mlp"):
                        sc.run(model, x, nets["honest_tr"], {"net": "none", "input": f"dx_{feat}"})
                    for n in ("honest_tr", "cheating"):
                        for model in ("sage", "gcn"):
                            sc.run(model, x, nets[n], {"net": n, "input": f"dx_{feat}"})
                # CLMBR 64 has no leak in its features: links only
                x = data.get(task, "clmbr64")
                sc.run("lr", x, nets["honest_tr"], {"net": "none", "input": "clmbr64"})
                for n in ("cheating", "cheating_tr"):
                    for model in ("sage", "gcn"):
                        sc.run(model, x, nets[n], {"net": n, "input": "clmbr64"})
                for n in ("honest_tr", "cheating", "random_tr"):
                    sc.run("sgc", x, nets[n], {"net": n, "input": "clmbr64"})
                    sc.run("lp", None, nets[n], {"net": n, "input": "none"})
                if k in (20, 0):  # the full-width CLMBR, narrowly
                    xw = data.get(task, "clmbr")
                    for model in ("lr", "mlp"):
                        sc.run(model, xw, nets["honest_tr"], {"net": "none", "input": "clmbr"})
                    sc.run(
                        "sage", xw, data.net(task, "honest"), {"net": "honest", "input": "clmbr"}
                    )
                    sc.run(
                        "sage", xw, data.rewired(task, seed), {"net": "random", "input": "clmbr"}
                    )
                sc.flush("J2b")
        save_scores(scorers, out, "J2b")


def j2r(data: Data, out: Path, hp: dict, seeds=SEEDS_20, budgets=BUDGETS, tasks=TASKS) -> None:
    """The random-network cells of J2a and J2b, rerun after the rewiring bug was fixed.
    GraphSAGE and GCN on `random` and `random_tr` (CLMBR 64, 20 seeds); SGC and label propagation on
    `random_tr`, and the full-width CLMBR GraphSAGE on `random` (5 seeds, 20 labels and all)."""
    scorers = []
    for task in tasks:
        sc = Scorer(data, task, hp, out / "J2r_random.csv")
        scorers.append(sc)
        x = data.get(task, "clmbr64")
        for seed in seeds:
            nets = {n: data.net(task, n, seed) for n in ("random", "random_tr")}
            for k in budgets:
                sc.start(k, seed)
                for n, ei in nets.items():
                    for model in ("sage", "gcn"):
                        sc.run(model, x, ei, {"net": n, "input": "clmbr64"})
                if seed < 5:
                    sc.run("sgc", x, nets["random_tr"], {"net": "random_tr", "input": "clmbr64"})
                    sc.run("lp", None, nets["random_tr"], {"net": "random_tr", "input": "none"})
                    if k in (20, 0):
                        xw = data.get(task, "clmbr")
                        sc.run("sage", xw, nets["random"], {"net": "random", "input": "clmbr"})
                sc.flush("J2r")
        save_scores(scorers, out, "J2r")


# --------------------------------------------------------------------------------------- J4
def j4(data: Data, out: Path, hp: dict, seeds=SEEDS_20, budgets=BUDGETS, tasks=TASKS) -> None:
    """Inductive check. CLMBR 64 refit on development stays only. In training the test stays have
    no links at all: the graph is mutual 10-NN among development stays. Test stays are attached only
    when scoring, by their 10 nearest development stays. Links are time-respecting throughout.
    'transductive' is the same models on the same features with the full honest_tr network."""
    scorers = []
    for task in tasks:
        sc = Scorer(data, task, hp, out / "J4_inductive.csv")
        scorers.append(sc)
        x = data.get(task, "clmbr64_dev")
        train_ei = data.tr(task, data.raw(task, "ind", "dev"))
        eval_ei = np.hstack([train_ei, data.tr(task, data.raw(task, "ind", "test_in"))])
        assert not np.isin(
            train_ei, data.get(task, "test")
        ).any(), "a training link touches a test stay"
        full = data.net(task, "honest_tr")
        for seed in seeds:
            for k in budgets:
                sc.start(k, seed)
                sc.run("mlp", x, full, {"net": "none", "protocol": "none"})
                for model in ("sage", "gcn"):
                    sc.run(model, x, full, {"net": "honest_tr", "protocol": "transductive"})
                    sc.run(
                        model,
                        x,
                        train_ei,
                        {"net": "honest_tr", "protocol": "inductive"},
                        eval_ei=eval_ei,
                    )
                sc.flush("J4")
        save_scores(scorers, out, "J4")


# --------------------------------------------------------------------------------------- J5, J3
def dev_cell(hp, model, x, ei, k, seed, fold, tr, va, train, fewshot, y):
    sub = draw(fewshot, y, tr, k, seed * 10 + fold)
    s = train.fit_predict(model, x, y, ei, sub, seed, scale_idx=tr, hp=hp.get(model))
    return train.metrics(y[va], s[va], float(y[sub].mean()))


def j5(data: Data, out: Path, hp: dict, seeds=(0, 1, 2), budgets=(20, 0), tasks=TASKS) -> None:
    """Dose-response: how the apparent gain (network minus MLP) grows with the leak window.
    Windows 0 (honest) ... all (cheating); links only (CLMBR 64) and links with the matching
    window of the diagnosis summary. Development folds."""
    train, fewshot = mods()
    path = out / "J5_dose.csv"
    wins = [
        (0, "primary", "honest", "dx_honest"),
        (30, "w30", "honest", "dxw30"),
        (90, "w90", "honest", "dxw90"),
        (365, "w365", "honest", "dxw365"),
        (9999, "primary", "leaky", "dx_leaky"),
    ]
    for task in tasks:
        y = data.get(task, "y")
        base = data.raw(task, "primary", "honest")
        for seed in seeds:
            for k in budgets:
                rows, t0 = [], time.time()
                for fold, (tr, va) in enumerate(data.folds(task, seed)):

                    def go(model, x, ei, tags, **kw):
                        m = dev_cell(
                            kw["hp"],
                            model,
                            x,
                            ei,
                            kw["k"],
                            kw["seed"],
                            kw["fold"],
                            kw["tr"],
                            kw["va"],
                            kw["train"],
                            kw["fewshot"],
                            kw["y"],
                        )
                        kw["rows"].append(
                            {
                                "task": kw["task"],
                                "model": model,
                                "k": kw["k"],
                                "seed": kw["seed"],
                                "fold": kw["fold"],
                                **tags,
                                **m,
                            }
                        )

                    ctx = {
                        "hp": hp,
                        "k": k,
                        "seed": seed,
                        "fold": fold,
                        "tr": tr,
                        "va": va,
                        "train": train,
                        "fewshot": fewshot,
                        "y": y,
                        "rows": rows,
                        "task": task,
                    }
                    go(
                        "mlp",
                        data.get(task, "clmbr64"),
                        base,
                        {"window": -1, "input": "clmbr64"},
                        **ctx,
                    )
                    for w, variant, cond, dx in wins:
                        ei = data.raw(task, variant, cond)
                        go(
                            "sage",
                            data.get(task, "clmbr64"),
                            ei,
                            {"window": w, "input": "clmbr64"},
                            **ctx,
                        )
                        go("mlp", data.get(task, dx), base, {"window": w, "input": "dx"}, **ctx)
                        go("sage", data.get(task, dx), ei, {"window": w, "input": "dx"}, **ctx)
                append(path, rows)
                print(f"J5 {task:17s} seed {seed} k {k:>2d} ({time.time() - t0:.0f}s)", flush=True)


def j3(data: Data, out: Path, hp: dict, seeds=(0, 1, 2), budgets=(20, 0), tasks=TASKS) -> None:
    train, fewshot = mods()
    path = out / "J3_variants.csv"
    for task in tasks:
        y, x = data.get(task, "y"), data.get(task, "clmbr64")
        base = data.raw(task, "primary", "honest")
        for seed in seeds:
            for k in budgets:
                rows, t0 = [], time.time()
                for fold, (tr, va) in enumerate(data.folds(task, seed)):
                    m = dev_cell(hp, "mlp", x, base, k, seed, fold, tr, va, train, fewshot, y)
                    rows.append(
                        {
                            "task": task,
                            "variant": "none",
                            "cond": "none",
                            "model": "mlp",
                            "k": k,
                            "seed": seed,
                            "fold": fold,
                            **m,
                        }
                    )
                    for v in data.manifest["variants"]:
                        for cond in ("honest", "leaky", "random"):
                            ei = data.raw(task, v, cond)
                            m = dev_cell(
                                hp, "sage", x, ei, k, seed, fold, tr, va, train, fewshot, y
                            )
                            rows.append(
                                {
                                    "task": task,
                                    "variant": v,
                                    "cond": cond,
                                    "model": "sage",
                                    "k": k,
                                    "seed": seed,
                                    "fold": fold,
                                    **m,
                                }
                            )
                append(path, rows)
                print(f"J3 {task:17s} seed {seed} k {k:>2d} ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------------------- output
def pack(out: Path, files: list[str], name: str) -> dict:
    """Zip finished outputs for download and print the hash to verify on the laptop."""
    z = Path(out).parent / f"{name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for fn in files:
            if (Path(out) / fn).exists():
                f.write(Path(out) / fn, fn)
    info = {"zip": str(z), "bytes": z.stat().st_size, "sha256": sha256(z)}
    print(info)
    return info


def sanity(out: Path) -> None:
    """Row counts and NaN counts for every finished CSV."""
    for fn in sorted(Path(out).glob("J*.csv")):
        d = pd.read_csv(fn)
        nan = f"NaN auroc {int(d['auroc'].isna().sum())}" if "auroc" in d else ""
        print(f"{fn.name:24s} rows {len(d):6d} {nan}")
