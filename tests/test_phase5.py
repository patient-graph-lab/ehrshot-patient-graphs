import pandas as pd

from ehrgraph.eval import phase5 as P


def _folds():
    rows = []
    for seed in (0, 1, 2):
        for cond, base in (("honest", 0.70), ("leaky", 0.75), ("random", 0.60)):
            for model, bump in (("gcn", 0.02), ("lr", 0.0)):
                for fold in range(5):
                    rows.append(
                        dict(
                            seed=seed,
                            task="t",
                            condition=cond,
                            embedding="e",
                            model=model,
                            fold=fold,
                            auroc=base + bump + 0.001 * seed,
                            auprc=0.3,
                        )
                    )
    return pd.DataFrame(rows)


def test_paired_contrast_is_difference_on_the_same_seed():
    ps = P.per_seed(_folds(), ["task", "condition", "embedding", "model"])
    c = P.paired_contrast(ps, "condition", "leaky", "honest", ["task", "embedding", "model"])
    assert (c["mean"].round(6) == 0.05).all() and (c["n_pos"] == 3).all()


def test_graph_free_rows_are_repeated_under_every_graph():
    df = _folds()
    df.loc[df.model == "lr", "condition"] = "none"
    df = df.drop_duplicates(["seed", "task", "condition", "embedding", "model", "fold"])
    out = P.expand_graph_free(df)
    assert set(out.loc[out.model == "lr", "condition"]) == set(P.GRAPHS)


def test_aggregate_rows_follow_the_frozen_schema_names():
    ps = P.per_seed(_folds(), ["task", "condition", "embedding", "model"])
    rows = P.aggregate_rows(ps.assign(), ps.assign(), "full")
    assert set(rows["condition"]) == {"safe", "leaky", "null_model"}
    assert rows["graph_variant"].str.endswith("_full").all()
    assert not rows.duplicated(["task", "condition", "graph_variant", "metric"]).any()


def test_aggregate_rows_carry_the_range_over_seeds():
    ps = P.per_seed(_folds(), ["task", "condition", "embedding", "model"])
    rows = P.aggregate_rows(ps, ps, "full")
    assert (rows["ci_low"] <= rows["value"]).all() and (rows["value"] <= rows["ci_high"]).all()
    assert (rows["ci_high"] > rows["ci_low"]).all()
