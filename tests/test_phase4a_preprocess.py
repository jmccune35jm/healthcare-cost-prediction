"""Fold-local preprocessing: leakage, missingness, redundancy, stability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from healthcare_cost.modeling import runner, spec
from healthcare_cost.modeling.preprocess import FoldPreprocessor, PreprocessError
from phase4a_helpers import load_registry, small_data

KINDS = {
    "INC": "dollar",
    "AMT": "dollar",
    "TOTEXPY1": "dollar",
    "PARTA": "dollar",
    "PARTB": "dollar",
    "CNT": "count",
    "CAT": "nominal",
    "ORD": "ordinal",
    "BIN": "binary",
    "AGE": "numeric",
}


def frame(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    parta = rng.gamma(1.0, 800.0, n).round()
    partb = rng.gamma(1.0, 500.0, n).round()
    values = pd.DataFrame(
        {
            "INC": rng.normal(40000, 30000, n).round(),  # legitimately negative
            "AMT": rng.gamma(0.5, 300.0, n),
            "TOTEXPY1": parta + partb,
            "PARTA": parta,
            "PARTB": partb,
            "CNT": rng.poisson(1.5, n).astype(float),
            "CAT": rng.integers(1, 5, n).astype(float),
            "ORD": rng.integers(1, 6, n).astype(float),
            "BIN": rng.integers(0, 2, n).astype(float),
            "AGE": rng.integers(18, 90, n).astype(float),
        }
    )
    codes = pd.DataFrame(0, index=values.index, columns=values.columns, dtype="int64")
    # structural -1 on AMT, ordinary missing -9 on ORD, legitimate negative INC (code 0)
    s = rng.random(n) < 0.15
    codes.loc[s, "AMT"] = -1
    values.loc[s, "AMT"] = np.nan
    m = rng.random(n) < 0.12
    codes.loc[m, "ORD"] = -9
    values.loc[m, "ORD"] = np.nan
    return values, codes


def make(kind: str, cols: list[str] | None = None) -> FoldPreprocessor:
    return FoldPreprocessor(kind, tuple(cols or KINDS), KINDS)


def test_transform_never_relearns_and_ignores_other_rows() -> None:
    v, c = frame()
    train = np.arange(0, 300)
    a = make("linear").fit(v.iloc[train], c.iloc[train])
    base = a.transform(v.iloc[300:], c.iloc[300:])
    v2 = v.copy()
    v2.iloc[300:] = v2.iloc[300:] * 1000.0 + 5.0  # wreck the non-training rows
    a.transform(v2.iloc[300:], c.iloc[300:])  # transform never refits
    assert np.array_equal(base, a.transform(v.iloc[300:], c.iloc[300:]))
    b = make("linear").fit(v2.iloc[train], c.iloc[train])
    assert a.names_ == b.names_
    assert np.array_equal(
        a.transform(v.iloc[train], c.iloc[train]),
        b.transform(v2.iloc[train], c.iloc[train]),
    )
    # a transformed row is a function of that row and the training fit only
    one = a.transform(v.iloc[[310]], c.iloc[[310]])
    assert np.array_equal(one[0], base[10])


def test_legitimate_negative_income_is_a_value_not_missing() -> None:
    v, c = frame()
    assert (v["INC"] < 0).any() and (c["INC"] == 0).all()
    pre = make("tree", ["INC"]).fit(v[["INC"]], c[["INC"]])
    x = pre.transform(v[["INC"]], c[["INC"]])
    assert np.array_equal(x[:, 0], v["INC"].to_numpy())  # untouched, negatives kept
    assert "INC__missing" not in pre.names_ and "INC__structural" not in pre.names_
    assert pre.metadata()["negative_dollar_values"]["INC"] > 0


def test_structural_and_ordinary_missingness_are_distinct() -> None:
    v, c = frame()
    pre = make("tree", ["AMT", "ORD"]).fit(v[["AMT", "ORD"]], c[["AMT", "ORD"]])
    assert "AMT__structural" in pre.names_
    assert "AMT__missing" not in pre.names_  # no ordinary missing in AMT
    meta = pre.metadata()
    assert meta["structural_state_counts"]["AMT"] > 0
    assert meta["ordinary_missing_counts"]["ORD"] > 0
    names = pre.names_
    assert "ORD__missing" in names and "ORD" in names  # ordinal stays numeric (tree)
    x = pre.transform(v[["AMT", "ORD"]], c[["AMT", "ORD"]])
    struct = x[:, names.index("AMT__structural")]
    assert np.array_equal(struct.astype(bool), (c["AMT"] == -1).to_numpy())


def test_median_imputation_uses_training_median_only() -> None:
    v, c = frame()
    train = np.arange(0, 250)
    pre = make("tree", ["AMT"]).fit(v.iloc[train][["AMT"]], c.iloc[train][["AMT"]])
    med = float(np.median(v["AMT"].iloc[train].dropna()))
    x = pre.transform(v[["AMT"]], c[["AMT"]])
    structural = (c["AMT"] == -1).to_numpy()
    assert np.allclose(x[structural, pre.names_.index("AMT")], med)


def test_unseen_level_and_rare_level_pooled() -> None:
    v, c = frame()
    v = v.copy()
    v.loc[v.index[:5], "CAT"] = 9.0  # rare level (5 < 10) in training
    pre = make("linear", ["CAT"]).fit(v[["CAT"]], c[["CAT"]])
    assert "CAT=__rare" in pre.names_
    test = v[["CAT"]].iloc[:3].copy()
    test["CAT"] = 77.0  # never seen
    x = pre.transform(test, c[["CAT"]].iloc[:3])
    assert np.all(np.isfinite(x))
    assert pre.metadata()["unseen_level_rows_transformed"] == 3


def test_constant_columns_are_dropped_and_recorded() -> None:
    v, c = frame()
    v["BIN"] = 1.0
    pre = make("tree", ["BIN", "AGE"]).fit(v[["BIN", "AGE"]], c[["BIN", "AGE"]])
    assert "BIN" not in pre.names_
    assert "BIN" in pre.metadata()["dropped_constant"] or any(
        "BIN" in d for d in pre.dropped_constant_
    )


def test_exact_accounting_total_pruned_for_linear_kept_by_tree_and_glm() -> None:
    v, c = frame()
    cols = ["TOTEXPY1", "PARTA", "PARTB"]
    lin = make("linear", cols).fit(v[cols], c[cols])
    assert lin.dropped_redundant_ == ["TOTEXPY1"]  # the raw total, last in priority
    assert "TOTEXPY1" not in lin.names_
    assert {"PARTA", "PARTB"} <= set(lin.names_)
    # log1p of a sum is not a linear function of the log1p of its parts
    glm = make("glm", cols).fit(v[cols], c[cols])
    assert not glm.dropped_redundant_ and "TOTEXPY1__log1p" in glm.names_
    tree = make("tree", cols).fit(v[cols], c[cols])
    assert "TOTEXPY1" in tree.names_ and not tree.dropped_redundant_


def test_redundancy_pruning_is_deterministic_and_order_stable() -> None:
    v, c = frame()
    cols = ["TOTEXPY1", "PARTA", "PARTB", "AMT"]
    a = make("linear", cols).fit(v[cols], c[cols])
    b = make("linear", cols).fit(v[cols], c[cols])
    assert a.names_ == b.names_ and a.dropped_redundant_ == b.dropped_redundant_
    shuffled = v.sample(frac=1.0, random_state=3)
    cc = c.loc[shuffled.index]
    s = make("linear", cols).fit(shuffled[cols], cc[cols])
    assert s.names_ == a.names_  # the same columns survive in any row order


def test_glm_has_only_log_dollar_columns_linear_has_both() -> None:
    v, c = frame()
    cols = ["AMT", "CNT"]
    glm = make("glm", cols).fit(v[cols], c[cols])
    assert "AMT" not in glm.names_ and "AMT__log1p" in glm.names_
    assert "CNT__log1p" in glm.names_ and "CNT" not in glm.names_
    lin = make("linear", cols).fit(v[cols], c[cols])
    assert "AMT" in lin.names_ and "AMT__log1p" in lin.names_
    assert "CNT" in lin.names_ and "CNT__log1p" not in lin.names_


def test_no_ordinal_or_nominal_code_enters_as_a_continuous_column() -> None:
    v, c = frame()
    for kind in ("linear", "glm"):
        pre = make(kind, ["CAT", "ORD", "BIN"]).fit(
            v[["CAT", "ORD", "BIN"]], c[["CAT", "ORD", "BIN"]]
        )
        assert all("=" in n for n in pre.names_), (kind, pre.names_)
    tree = make("tree", ["CAT", "ORD"]).fit(v[["CAT", "ORD"]], c[["CAT", "ORD"]])
    assert "ORD" in tree.names_  # ordered codes stay numeric for trees
    assert all(n.startswith("CAT=") for n in tree.names_ if n.startswith("CAT"))


def test_extreme_scale_stays_finite_and_standardized() -> None:
    v, c = frame()
    v = v.copy()
    v[["AMT", "PARTA"]] *= 1e9
    pre = make("linear", ["AMT", "PARTA", "AGE"]).fit(
        v[["AMT", "PARTA", "AGE"]], c[["AMT", "PARTA", "AGE"]]
    )
    x = pre.transform(v[["AMT", "PARTA", "AGE"]], c[["AMT", "PARTA", "AGE"]])
    assert np.all(np.isfinite(x))
    assert np.allclose(x.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(x.std(axis=0), 1.0, atol=1e-6)


def test_undocumented_negative_dollar_does_not_break_log1p() -> None:
    v, c = frame()
    v = v.copy()
    v.loc[v.index[:30], "AMT"] = -50.0
    c.loc[c.index[:30], "AMT"] = 0
    pre = make("glm", ["AMT"]).fit(v[["AMT"]], c[["AMT"]])
    assert np.all(np.isfinite(pre.transform(v[["AMT"]], c[["AMT"]])))


def test_forbidden_and_unknown_columns_are_refused() -> None:
    for bad in ("TOTEXPY2", "TOTPRVY2", "LONGWT", "VARPSU", "VARSTR", "DUID", "PANEL"):
        with pytest.raises(PreprocessError):
            FoldPreprocessor("tree", (bad,), {bad: "dollar"})
    with pytest.raises(PreprocessError):
        FoldPreprocessor("tree", ("NOT_A_COLUMN",), KINDS)
    with pytest.raises(PreprocessError):
        FoldPreprocessor("bogus", ("AGE",), KINDS)


def test_transform_before_fit_and_misaligned_frames_refused() -> None:
    v, c = frame()
    pre = make("tree", ["AGE"])
    with pytest.raises(PreprocessError):
        pre.transform(v[["AGE"]], c[["AGE"]])
    pre.fit(v[["AGE"]], c[["AGE"]])
    with pytest.raises(PreprocessError):
        pre.transform(v[["AGE"]], c[["AGE"]].iloc[:10])


def test_no_policy_column_is_forbidden_and_reduced_policy_drops_prior_expenditure() -> (
    None
):
    reg = load_registry()
    data = small_data()
    primary = runner.policy_columns(reg, "primary")
    reduced = runner.policy_columns(reg, spec.REDUCED_POLICY)
    assert len(primary) == 54 and len(reduced) == 35
    assert set(reduced) < set(primary)
    removed = set(primary) - set(reduced)
    assert len(removed) == 19 and all(data.kinds[c] == "dollar" for c in removed)
    for kind in ("linear", "glm", "tree"):
        pre = FoldPreprocessor(kind, primary, data.kinds).fit(data.features, data.codes)
        assert all(
            not n.startswith(("TOTEXPY2", "LONGWT", "VARPSU")) for n in pre.names_
        )
    pre_r = FoldPreprocessor("tree", reduced, data.kinds).fit(data.features, data.codes)
    assert "TOTEXPY1" not in pre_r.names_
    assert not any(n.split("=")[0].split("__")[0] in removed for n in pre_r.names_)


def test_fit_on_real_shaped_synthetic_data_all_kinds_finite() -> None:
    reg = load_registry()
    data = small_data()
    cols = runner.policy_columns(reg, "primary")
    for kind in ("linear", "glm", "tree"):
        pre = FoldPreprocessor(kind, cols, data.kinds).fit(data.features, data.codes)
        x = pre.transform(data.features, data.codes)
        assert x.shape[1] == len(pre.names_) and np.all(np.isfinite(x))
        assert len(set(pre.names_)) == len(pre.names_)
