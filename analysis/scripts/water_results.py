"""Reconstruct the pair-mean comparisons and water contrasts from saved observations.

Run with --check to compare the reconstructed results with the committed tables.
File names are stable. Use export_article.py to copy results by article number.
Only pandas and NumPy are needed. No estimators are fitted.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
PRIMARY = EVIDENCE / "model24_topsis_v1"
VALIDATION = EVIDENCE / "reviewer_validation_v1"
FULL = EVIDENCE / "full24_v5"
WATER = EVIDENCE / "adsorption_figure6_v2"
OUT = ROOT / "results" / "water"
RULES = ["Point", "Contrast", "TOPSIS"]
TRACKS = {"exact": "Condition", "broad": "Context", "source": "Source"}
KEY = ["condition_a", "condition_b"]
GROUP = ["source", "pair_id", "exact_block"]
MEASURES = ["contrast_mae_pp", "selection_loss_pp", "wrong", "n_queries"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=True)


def score(frame):
    """Eq. S1. Average queries within blocks, then blocks, pairs and sources."""
    require(len(frame) > 0 and np.isfinite(frame.prediction).all(), "Missing prediction")
    wrong = (frame.prediction < 0) != (frame.observed < 0)
    x = frame.assign(
        error=(frame.prediction - frame.observed).abs(), loss=wrong * frame.observed.abs()
    )
    blocks = x.groupby(GROUP)[["error", "loss"]].mean()
    means = blocks.groupby(level=[0, 1]).mean().groupby(level=0).mean().mean() * 100
    return [means.error, means.loss, int(wrong.sum()), len(frame)]


def fold_predictions(folder, track, seed, fixed, conditions):
    """Check the test assignment and independently reconstruct each training mean."""
    parts = []
    for fold in range(5):
        path = folder / f"s{seed}_{track}_{fold:02d}"
        metadata = json.loads((path / "complete.json").read_text(encoding="utf8"))
        require(
            (metadata["seed"], metadata["track"], metadata["fold"]) == (seed, track, fold),
            f"Unexpected fold at {path.name}",
        )
        split = pd.read_csv(path / "split.csv").set_index("condition_id", verify_integrity=True)
        test = split.loc[conditions.index, "outer_test"]
        require(len(split) == len(test) and test.dtype == bool, "Invalid split")
        require(
            test.groupby(conditions[f"{track}_block"]).nunique().eq(1).all(),
            "A group crosses a fold boundary",
        )
        in_test = fixed.condition_a.map(test)
        require(in_test.equals(fixed.condition_b.map(test)), "Split pair")
        training = fixed.loc[~in_test]
        history = (
            training.groupby(["pair_id", "exact_block"])["observed"].mean().groupby(level=0).mean()
        )
        expected = fixed.loc[in_test].set_index(KEY)
        pairs = pd.read_csv(
            path / "pairs.csv", usecols=KEY + GROUP + ["observed", "prediction", "strategy", "id"]
        )
        for baseline in ("Constant", "Operations"):
            rows = pairs.loc[pairs.strategy == baseline].set_index(KEY, verify_integrity=True)
            require(len(rows) == len(expected) and rows.loc[expected.index].prediction.eq(0).all(),
                    f"Nonzero or missing {baseline} contrast in {path.name}")
        for rule in ["History", *RULES]:
            data = pairs.loc[pairs.strategy == rule].set_index(KEY, verify_integrity=True)
            require(len(data) == len(expected), f"Missing queries in {path.name}")
            data = data.loc[expected.index]
            require(data[GROUP].equals(expected[GROUP]), f"Pair labels in {path.name}")
            close(data.observed, expected.observed)
            if rule == "History":
                close(data.prediction, expected.pair_id.map(history))
            else:
                require(data.id.eq(metadata["selected"][rule]).all(), f"Selection in {path.name}")
            parts.append(data.reset_index())
    return pd.concat(parts, ignore_index=True)


def comparison_tables(conditions, fixed, metrics):
    protocol = json.loads((VALIDATION / "repeat_protocol.json").read_text(encoding="utf8"))
    seeds = protocol["original_seeds"] + protocol["additional_seeds"]
    require(len(set(seeds)) == len(seeds) == 10, "Expected ten distinct partitions")
    scores, coverage = [], []
    original = metrics.set_index(["seed", "track", "strategy"], verify_integrity=True)
    for seed in seeds:
        folder = PRIMARY if seed in protocol["original_seeds"] else VALIDATION / "repeated_fits"
        for track in ("broad", "exact"):
            raw = fold_predictions(folder, track, seed, fixed, conditions)
            hist = raw.loc[raw.strategy == "History"].set_index(KEY, verify_integrity=True)
            require(len(hist) == len(fixed), "Incomplete partition")
            mask = hist.prediction.notna()
            retained = hist.loc[mask]
            coverage.append(
                [
                    track,
                    seed,
                    len(hist),
                    len(retained),
                    retained.source.nunique(),
                    retained.pair_id.nunique(),
                    retained.exact_block.nunique(),
                    " / ".join(sorted(hist.loc[~mask, "pair_id"].unique())),
                ]
            )
            for rule in ["Contrast", "History", "Point", "TOPSIS"]:
                data = (
                    raw.loc[raw.strategy == rule]
                    .set_index(KEY, verify_integrity=True)
                    .loc[hist.index]
                )
                # Verify the per-strategy metrics before matching. These have different
                # denominators in two partitions and cannot be subtracted directly.
                own = score(data.dropna(subset=["prediction"]))
                close(own, original.loc[(seed, track, rule), MEASURES].to_numpy(float))
                require(rule == "History" or data.prediction.notna().all(), "Missing model output")
                scores.append([seed, track, rule, *score(data.loc[mask])])

    scores = pd.DataFrame(scores, columns=["seed", "track", "strategy", *MEASURES])
    coverage = pd.DataFrame(
        coverage,
        columns=[
            "track",
            "seed",
            "total",
            "comparisons",
            "sources",
            "pairs",
            "blocks",
            "excluded_pair",
        ],
    )
    counts = coverage.set_index(["track", "seed"])
    require(
        counts.loc[counts.comparisons < counts.total, "comparisons"].to_dict()
        == {("broad", 91): 517, ("broad", 211): 512},
        "Unexpected pair coverage",
    )
    wide = scores.pivot(index=["track", "seed"], columns="strategy", values=MEASURES)
    rows, summary = [], []
    for track in ("exact", "broad"):
        t = wide.loc[track]
        for rule in RULES:
            gain = t.contrast_mae_pp.History - t.contrast_mae_pp[rule]
            reduction = t.selection_loss_pp.History - t.selection_loss_pp[rule]
            for seed in t.index:
                rows.append(
                    [
                        track,
                        seed,
                        rule,
                        int(t.n_queries.History[seed]),
                        gain[seed],
                        reduction[seed],
                        int(t.wrong.History[seed]),
                        int(t.wrong[rule][seed]),
                    ]
                )
            if track == "exact":
                require((gain > 0).all() and (reduction < 0).all(), "Operating-condition result")
            for complete in [False, True] if track == "broad" else [False]:
                take = (
                    (t.n_queries.History == len(fixed)) if complete else np.ones(len(t), dtype=bool)
                )
                x, y = gain[take], reduction[take]
                label = TRACKS[track] + (", full coverage" if complete else "")
                summary.append(
                    [
                        label,
                        rule,
                        x.median(),
                        x.min(),
                        x.max(),
                        int((x > 0).sum()),
                        len(x),
                        y.median(),
                    ]
                )
    gains = pd.DataFrame(
        rows,
        columns=[
            "holdout",
            "seed",
            "rule",
            "comparisons",
            "gain_pp",
            "loss_reduction_pp",
            "wrong_mean",
            "wrong_rule",
        ],
    )
    summary = pd.DataFrame(
        summary,
        columns=[
            "holdout",
            "rule",
            "median_gain_pp",
            "min_gain_pp",
            "max_gain_pp",
            "lower_mae",
            "partitions",
            "median_loss_reduction_pp",
        ],
    )
    # Keep the historical CSV entry point, with both sets of paired metrics side by side.
    keys = ["seed", "track"]
    paired = scores.loc[scores.strategy != "History"].merge(
        scores.loc[scores.strategy == "History", keys + MEASURES].rename(
            columns={c: "history_" + c for c in MEASURES}
        ),
        on=keys,
        validate="many_to_one",
    )
    require(paired.n_queries.equals(paired.history_n_queries), "Mismatched denominator")
    paired["improvement_over_history_pp"] = paired.history_contrast_mae_pp - paired.contrast_mae_pp
    paired["loss_reduction_pp"] = paired.history_selection_loss_pp - paired.selection_loss_pp
    paired = (
        metrics[keys + ["strategy", "point_mae_pp", "pooled_r2"]]
        .merge(paired, on=keys + ["strategy"], validate="one_to_one")
        .sort_values(keys + ["strategy"])
    )
    # Fig. 1c,d use the opposite direction and express the stored estimates as fractions.
    intervals = pd.read_csv(FULL / "conditional_block_resampling.csv")
    for item in intervals.itertuples():
        row = paired.loc[
            (paired.track == item.track)
            & (paired.seed == item.seed)
            & (paired.strategy == item.strategy)
        ].iloc[0]
        expected = (
            row.improvement_over_history_pp if item.metric == "error" else row.loss_reduction_pp
        )
        close(-100 * item.estimate, expected)
    result = {
        OUT / "matched_scores.csv": scores,
        OUT / "matched_gains.csv": gains,
        OUT / "pair_coverage.csv": coverage,
        OUT / "table_s11.csv": summary.sort_values("holdout", kind="stable"),
        VALIDATION / "repeated_rule_comparisons.csv": paired,
    }
    return result


def water_tables(conditions):
    """Table S8 and Fig. 3i use only complete two-material, two-water matches."""
    f = pd.read_csv(WATER / "material_water_four_condition_comparisons.csv")
    keys = [
        "source_candidate",
        "Pollutant",
        "Adsorption type",
        "Adsorption time",
        "Initial concentration",
        "Solution pH",
        "RPM",
        "Volume",
        "Adsorbent dosage",
        "Adsorption temperature",
        "Ion concentration",
        "Humic acid",
    ]
    require(len(f) == 119 and f["Adsorption type"].eq("Single").all(), "Water match population")
    ids = [f"condition_{m}_{w}" for w in ["first", "second"] for m in ["a", "b"]]
    require(f[ids].nunique(axis=1).eq(4).all() and not f.duplicated(ids).any(), "Duplicate match")
    block_keys = ["pair", *[key for key in keys if key != "Adsorption time"]]
    blocks = pd.factorize(pd.MultiIndex.from_frame(f[block_keys]), sort=True)[0]
    require(np.array_equal(blocks, f.context_block), "Time-block mismatch")
    removal = []
    for water in ("first", "second"):
        for material in ("a", "b"):
            values = conditions.loc[f[f"condition_{material}_{water}"]].reset_index()
            for field in keys:
                require(values[field].equals(f[field]), f"Unmatched {field}")
            require(values.Adsorbent.equals(f["material_" + material]), "Material mismatch")
            require(values["Wastewater type"].equals(f["water_" + water]), "Water mismatch")
            removal.append(100 * (1 - values.r))
    a, b, u, v = removal
    f = f.assign(first=a - b, second=u - v, change_a=u - a, change_b=v - b, change=u - v - a + b)
    close(f["first"], f.advantage_first_pp)
    close(f["second"], f.advantage_second_pp)
    close(f.change, f.interaction_pp)
    close(f.change, f.change_a - f.change_b)
    measures = ["first", "second", "change_a", "change_b", "change"]
    index = ["pair_label", "Pollutant"]
    block = f.groupby(index + ["context_block"])[measures].mean().reset_index()
    grouped = block.groupby(index)
    summary = grouped[measures].mean()
    summary["blocks"] = grouped.size()
    summary["lower_blocks"] = block.assign(lower=block.change < 0).groupby(index).lower.sum()
    summary["matches"] = f.groupby(index).size()
    summary["lower_matches"] = f.assign(lower=f.change < 0).groupby(index).lower.sum()
    fig = pd.read_csv(WATER / "material_water_context_means.csv").set_index("context_block")
    close(block.change, fig.loc[block.context_block, "interaction_pp"])
    p5 = f.loc[f.pair_label == "P5"]
    require(
        len(p5) == 44
        and p5.context_block.nunique() == 23
        and p5.change.lt(0).all()
        and p5.source_candidate.eq("SI_ref_18").all()
        and p5.water_first.eq("Lake water").all()
        and p5.water_second.eq("Secondary effluent").all(),
        "Check P5 water comparison",
    )
    return {OUT / "water_gains.csv": summary.reset_index(), OUT / "water_blocks.csv": block}


def reference_tables(metrics):
    """Table 1 uses seed 11. Table S6 reports three-seed medians and six omission ranges."""
    weights = pd.read_csv(FULL / "outer_weight_and_ablation_metrics.csv")
    omission = pd.read_csv(FULL / "source_omission_metrics.csv")
    reference = metrics.loc[metrics.seed == 11].set_index(["track", "strategy"])
    columns = ["point_mae_pp", "contrast_mae_pp", "selection_loss_pp", "wrong"]
    table3, sensitivity = [], []
    for track, label in TRACKS.items():
        for rule in ["Constant", "History", *RULES]:
            values = reference.loc[(track, rule), columns].tolist()
            if rule == "History" and track == "source":
                values = [np.nan] * 4
            table3.append([label, "Pair mean" if rule == "History" else rule, *values])
        subset = weights.loc[weights.track == track]
        alt = subset.loc[(subset.rule == "No_loss") & (subset.seed == 11)].iloc[0]
        table3.append(
            [
                label,
                "TOPSIS without loss",
                100 * alt.point_mae,
                100 * alt.contrast_mae,
                100 * alt.selection_loss,
                alt.wrong,
            ]
        )
        for rule in ("Full", "No_point", "No_contrast", "No_loss"):
            x = subset.loc[subset.rule == rule]
            require(len(x) == 3, "Missing criterion sensitivity partition")
            sensitivity.append(
                [
                    label,
                    rule.replace("_", " "),
                    100 * x.contrast_mae.median(),
                    100 * x.selection_loss.median(),
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                ]
            )
    for track in ("exact", "broad"):
        x = omission.loc[(omission.seed == 11) & (omission.track == track)]
        for rule in RULES:
            m = x.loc[x.strategy == rule].set_index("omitted")
            h = x.loc[x.strategy == "History"].set_index("omitted").loc[m.index]
            require(len(m) == 6 and m.n.equals(h.n), "Omission support mismatch")
            err = 100 * (m.contrast_mae - h.contrast_mae)
            loss = 100 * (m.selection_loss - h.selection_loss)
            sensitivity.append(
                [
                    TRACKS[track],
                    "omit / " + rule,
                    np.nan,
                    np.nan,
                    err.min(),
                    err.max(),
                    loss.min(),
                    loss.max(),
                ]
            )
    return {
        OUT / "table_3.csv": pd.DataFrame(table3, columns=["holdout", "rule", *columns]),
        OUT
        / "table_s4.csv": pd.DataFrame(
            sensitivity,
            columns=[
                "holdout",
                "rule",
                "median_mae_pp",
                "median_loss_pp",
                "min_mae_difference_pp",
                "max_mae_difference_pp",
                "min_loss_difference_pp",
                "max_loss_difference_pp",
            ],
        ),
    }


def coverage_tables(c, fixed):
    """Generate the remaining numerical summaries from the archived conditions and predictions."""
    src = c.groupby("source_candidate")
    s2 = src.agg(
        conditions=("r", "size"),
        blocks=("exact_block", "nunique"),
        contexts=("broad_block", "nunique"),
        pollutants=("Pollutant", "nunique"),
        waters=("Wastewater type", "nunique"),
    )
    s2["materials"] = src.Adsorbent.apply(lambda x: " / ".join(sorted(x.unique())))
    s8 = s2[["conditions"]].copy()
    s8["matched"] = (
        c.index.to_series()
        .isin(pd.unique(fixed[KEY].to_numpy().ravel()))
        .groupby(c.source_candidate)
        .sum()
    )
    s8["queries"] = fixed.groupby("source").size().reindex(s8.index, fill_value=0)
    s8.loc["Total"] = s8.sum()
    s8["coverage_pct"] = 100 * s8.matched / s8.conditions
    require(s8.loc["Total"].tolist()[:3] == [1279, 1051, 559], "Condition coverage")
    table2 = (
        fixed.groupby(["source", "pair_id"])
        .agg(
            queries=("observed", "size"),
            blocks=("exact_block", "nunique"),
            contexts=("broad_block", "nunique"),
            positive=("observed", lambda x: (x > 0).sum()),
            negative=("observed", lambda x: (x < 0).sum()),
            minimum_pp=("observed", lambda x: 100 * x.min()),
            maximum_pp=("observed", lambda x: 100 * x.max()),
        )
        .reset_index()
    )
    table2.insert(0, "pair", [f"P{i}" for i in range(1, 9)])
    require(((table2.positive > 0) & (table2.negative > 0)).sum() == 1, "Rank changes")
    features = ["Solution pH", "Adsorption temperature"]
    s5 = pd.concat(
        [
            c.groupby(k)
            .source_candidate.agg(conditions="size", sources="nunique")
            .rename_axis("level")
            .reset_index()
            .assign(feature=k)
            for k in features
        ]
    )
    obs = pd.read_csv(EVIDENCE / "adsorption_effects_v1/observed_operational_contrasts.csv")
    s9 = pd.crosstab(obs.Pollutant, obs.feature)[features]
    require(s9.sum().tolist() == [39, 99], "Operational matches")
    s6 = pd.read_csv(VALIDATION / "query_agreement.csv")
    s6 = s6.loc[
        (s6.seed == 11) & (s6.strategy == "TOPSIS"),
        ["track", "pair_number", "n_queries", "query_r2", "query_spearman", "query_mae_pp"],
    ]
    s7 = pd.read_csv(VALIDATION / "input_sensitivity.csv")
    s7 = (
        s7.groupby(["track", "method", "variant"], sort=False)[["point_mae_pp", "contrast_mae_pp"]]
        .median()
        .reset_index()
    )
    require(len(s6) == 24 and len(s7) == 30, "Incomplete model diagnostics")
    s6["holdout"] = s6.track.map(TRACKS)
    s7["holdout"] = s7.track.map(TRACKS)
    return {
        OUT / "table_2.csv": table2,
        OUT / "table_s2.csv": s2.reset_index(),
        OUT / "table_s5.csv": s5,
        OUT / "table_s6.csv": s6.sort_values(["holdout", "pair_number"]),
        OUT / "table_s7.csv": s7,
        OUT / "table_s8.csv": s8.reset_index(),
        OUT / "table_s9.csv": s9.rename_axis(columns=None).reset_index(),
    }


def input_tables(c):
    """Table S2 describes the 1,279 analysis conditions. Candidate settings inform Table S5."""
    numeric = [
        "Pyrolysis temperature",
        "O/C",
        "Surface area",
        "Pore volume",
        "Average pore size",
        "log_time",
        "Solution pH",
        "RPM",
        "Adsorption temperature",
    ]
    categories = ["Pollutant", "Wastewater type", "Adsorption type"]
    rows = []
    for field in [*numeric, *categories, "r"]:
        x = c[field]
        if field in categories:
            # Correct only the displayed spelling. Matching and fitting use source labels.
            counts = x.value_counts().rename(index={"Competative": "Competitive"})
            levels = " | ".join(f"{k} {v}" for k, v in counts.items())
            rows.append([field, *([np.nan] * 5), x.nunique(), levels, x.isna().sum()])
        else:
            rows.append(
                [field, *x.quantile([0, 0.25, 0.5, 0.75, 1]).tolist(), np.nan, "", x.isna().sum()]
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "field",
            "minimum",
            "q1",
            "median",
            "q3",
            "maximum",
            "levels",
            "counts",
            "missing",
        ],
    )
    configs = json.loads((PRIMARY / "protocol.json").read_text(encoding="utf8"))["configs"]
    require(len(configs) == 45 and len({r["method"] for r in configs}) == 24, "Candidate count")
    s3 = pd.DataFrame(configs)
    s3["parameters"] = s3.parameters.apply(lambda obj: json.dumps(obj, sort_keys=True))
    return {OUT / "table_1.csv": table, OUT / "table_s3.csv": s3}


def capacity_table():
    """Fig. S8. Distinguish the median source score from the pooled source score."""
    directory = EVIDENCE / "original_capacity_validation_v2"
    metrics = pd.read_csv(directory / "metrics.csv")
    predictions = pd.read_csv(directory / "predictions.csv")

    def evaluate(data):
        residual = data.observed - data.prediction
        r2 = 1 - (residual**2).sum() / ((data.observed - data.observed.mean()) ** 2).sum()
        return r2, residual.abs().mean()

    require(len(metrics) == 47, "Missing capacity partitions")
    for row in metrics.itertuples():
        x = predictions.loc[(predictions.track == row.track) & (predictions.seed == row.seed)]
        require(len(x) == row.n_test, "Capacity observation count")
        close(evaluate(x), [row.r2, row.mae])
    summary = metrics.groupby("track", sort=False)[["r2", "mae"]].median().reset_index()
    summary["aggregation"] = "median"
    source = predictions.loc[predictions.track == "Source holdout"]
    require(len(source) == source.raw_row_excel.nunique() == 3757, "Source coverage")
    summary.loc[len(summary)] = ["Source holdout", *evaluate(source), "pooled"]
    return {OUT / "capacity.csv": summary.rename(columns={"mae": "mae_mg_g"})}


def discussion_tables(conditions, fixed):
    """Pair reuse, outer error rankings, and errors behind the context comparisons."""
    m = pd.read_csv(PRIMARY / "metrics.csv")
    exclude = ["History", "Constant", "Operations", *RULES]
    methods = m[~m.strategy.isin(exclude)]
    correlations = []
    for (track, seed), group in methods.groupby(["track", "seed"]):
        require(len(group) == group.strategy.nunique() == 24, "Method coverage")
        ranks = group[["point_mae", "contrast_mae"]].rank(method="average")
        correlations.append([track, seed, ranks.point_mae.corr(ranks.contrast_mae)])
    shared = fixed.loc[
        (fixed.source == "SI_ref_13") & fixed.condition_b.duplicated(keep=False),
        [*KEY, "exact_block", "Adsorption time", "observed"],
    ].copy()
    shared["nitrogen_a"] = shared.condition_a.map(conditions.N)
    shared["advantage_pp"] = 100 * shared.pop("observed")
    require(len(shared) == 2 and shared.condition_b.nunique() == 1, "P1 shared measurement")
    columns = [*KEY, "track", "seed", "strategy", "pair_id", "exact_block", "observed", "prediction"]
    pairs = pd.read_csv(PRIMARY / "pairs.csv", usecols=columns)
    pairs = pairs[pairs.track.eq("broad")]
    ref = pairs[(pairs.strategy == "TOPSIS") & (pairs.seed == 11)]
    require(len(ref) == len(fixed) == 559, "Reference context coverage")
    blocks = ref.groupby(["pair_id", "exact_block"])[["observed", "prediction"]].mean()
    means = (blocks.groupby(level=0).mean() * 100).rename(
        columns={"observed": "observed_pp", "prediction": "predicted_pp"}
    )
    means["bias_pp"] = means.predicted_pp - means.observed_pp
    comparison = pairs[(pairs.strategy == "Contrast") & (pairs.seed == 23)]
    wrong = comparison[(comparison.observed < 0) != (comparison.prediction < 0)].copy()
    wrong["observed_pp"] = 100 * wrong.pop("observed")
    wrong["predicted_pp"] = 100 * wrong.pop("prediction")
    return {
        OUT / "shared_p1.csv": shared,
        OUT / "outer_error_ranks.csv": pd.DataFrame(
            correlations, columns=["track", "seed", "spearman_point_contrast"]
        ),
        OUT / "context_pair_means.csv": means.reset_index(),
        OUT / "context_wrong_choices_23.csv": wrong,
    }


def rebuild(check=False):
    conditions = pd.read_csv(PRIMARY / "analysis_conditions.csv").set_index(
        "condition_id", verify_integrity=True
    )
    raw = pd.read_csv(ROOT / "data/condition_data.csv")
    eligible = raw.loc[(raw.Adsorbent != "PAC") & (raw["Adsorption time"] > 0)].set_index(
        "condition_id"
    )
    require(len(raw) == 1348 and len(eligible) == 1279, "Population size")
    pd.testing.assert_frame_equal(
        conditions[eligible.columns], eligible, check_exact=False, rtol=0, atol=1e-12
    )
    fixed = pd.read_csv(PRIMARY / "fixed_pair_queries.csv")
    close(fixed.observed, fixed.condition_b.map(conditions.r) - fixed.condition_a.map(conditions.r))
    fields = ["log_time", "Solution pH", "RPM", "Adsorption temperature",
              "Pollutant", "Wastewater type", "Adsorption type"]
    left = conditions.loc[fixed.condition_a, fields].reset_index(drop=True)
    right = conditions.loc[fixed.condition_b, fields].reset_index(drop=True)
    require(left.equals(right), "Different operating inputs within a matched pair")
    metrics = pd.read_csv(VALIDATION / "expanded_rule_metrics_pp.csv")
    baseline = score(fixed.assign(prediction=0.0))
    for rule in ("Constant", "Operations"):
        scores = metrics.loc[metrics.strategy == rule, MEASURES]
        require(len(scores) == 23, f"Incomplete {rule} results")
        close(scores.to_numpy(), np.tile(baseline, (len(scores), 1)))
    results = {
        **comparison_tables(conditions, fixed, metrics),
        **water_tables(conditions),
        **discussion_tables(conditions, fixed),
        **input_tables(conditions),
        **capacity_table(),
        **reference_tables(metrics),
        **coverage_tables(conditions, fixed),
    }
    for path, frame in results.items():
        if check:
            saved = pd.read_csv(path, keep_default_na=False, na_values=[""])
            expected = frame.reset_index(drop=True).replace("", np.nan)
            pd.testing.assert_frame_equal(
                saved,
                expected,
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=1e-10,
                obj=path.name,
            )
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            frame.to_csv(path, index=False, lineterminator="\n")
    print(results[OUT / "table_s11.csv"].round(5).to_string(index=False))
    print(results[OUT / "water_gains.csv"].round(2).to_string(index=False))
    print(
        "Checked" if check else "Wrote",
        len(results),
        "tables from 100 grouped folds and 119 water matches.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check all tables without writing.")
    rebuild(parser.parse_args().check)
