# Guide to the numerical results

All removal differences and errors are in percentage points (pp). Capacity has units of mg/g. The tables retain precision so that differences can be calculated before rounding. Blank cells indicate unavailable or inapplicable quantities.

## Tables

| Article item | Numerical inputs and summaries |
|---|---|
| Table 1 | [Predictors and response](table_1.csv). The display spelling “Competitive” corresponds to the original category “Competative”. The models use the original label. |
| Table 2 | [Eight material pairs](table_2.csv). Positive means greater removal by material a. |
| Table 3 | [Reference partition](table_3.csv), seed 11. The last rule omits selection loss from TOPSIS. |
| Table S1 | [Source fields](../../../dataset/Raw_data.csv), [condition variables](../../data/condition_data.csv) and [record map](../../data/raw_to_condition.csv). |
| Table S2 | [Coverage by publication](table_s2.csv). Source codes such as SI_ref_18 correspond to S18. |
| Table S3 | [Candidate settings](table_s3.csv), [fixed parameters](../../evidence/full24_v5/full_estimator_parameters.json) and [estimator definitions](../../scripts/model24_registry.py). |
| Table S4 | [Criterion omissions and source omissions](table_s4.csv). Rows for a criterion show medians over three primary partitions. Source omissions show the range of model minus Pair mean for six omitted publications at seed 11. |
| Table S5 | [Observed pH and temperature levels](table_s5.csv). |
| Table S6 | [Within-pair performance](table_s6.csv). Each query receives equal weight within a pair. |
| Table S7 | [Median performance across three partitions](table_s7.csv) for the five input variants. |
| Table S8 | [Condition and comparison coverage](table_s8.csv). Shared conditions are counted once. |
| Table S9 | [Matched pH and temperature counts](table_s9.csv) by pollutant. |
| Table S10 | [Changes between waters](water_gains.csv) and [block means](water_blocks.csv). |
| Table S11 | [Partition summaries](table_s11.csv), [individual gains](matched_gains.csv), [scores](matched_scores.csv) and [coverage](pair_coverage.csv). |

## Paired predictions

The stored names `exact`, `broad` and `source` denote operating-condition, chemical-context and publication holdout. `History` denotes the training-pair mean. The contrast is removal by material a minus removal by b. A prediction of zero selects a. `wrong` counts incorrect decisions. The loss is the absolute observed difference for an incorrect decision and zero otherwise. The averages of absolute error and loss give equal weight to sources, pairs within sources, operating blocks within pairs, and observations within blocks.

Each row of [matched_gains.csv](matched_gains.csv) reports a rule and a partition. The fields `gain_pp` and `loss_reduction_pp` equal Pair mean minus the rule on the same comparisons. The fields `wrong_mean` and `wrong_rule` are unweighted counts. [Table S11](table_s11.csv) uses within-partition differences before taking medians. The complete-coverage subset includes only partitions with all 559 comparisons. The [conditional intervals for Fig. 3](../../evidence/full24_v5/conditional_block_resampling.csv) use the opposite sign, model minus Pair mean, and are stored as fractions. Multiply by 100 to obtain pp.

## Changes between waters

For each row of [water_gains.csv](water_gains.csv), `first` and `second` give mean signed removal advantages in the first and second waters. For P5 the waters are lake water and secondary effluent. For P6–P8 they are groundwater and lake water. `change_a` and `change_b` give second minus first removal for each material. Their difference, `change`, equals the change in advantage. `matches` and `lower_matches` count tests before time averaging. `blocks` and `lower_blocks` count groups after time averaging. Negative changes indicate a smaller signed advantage in the second water.

The four measurements for every comparison can be traced through [condition identifiers](../../evidence/adsorption_figure6_v2/material_water_four_condition_comparisons.csv). Fig. 5f uses [material-specific matches](../../evidence/adsorption_figure6_v2/pollutant_water_responses.csv). Fig. 5i and Table S10 require the complete four measurements in a comparison. The two panels can therefore have different denominators.

## Figure data

| Figures | Files and directories |
|---|---|
| 1, S1, S3 | [Eligible conditions, fixed pairs and individual model results](../../evidence/model24_topsis_v1/) |
| 2, 3, S2 | [Transfer, pair-level and block-resampling results](../../evidence/full24_v5/) and [within-pair metrics](../../evidence/reviewer_validation_v1/query_agreement.csv) |
| 4 | [Matched gains](matched_gains.csv), [input controls](../../evidence/reviewer_validation_v1/input_sensitivity.csv) and [profile permutations](../../evidence/reviewer_validation_v1/profile_permutation_metrics.csv) |
| 5 | [Conditional effects](../../evidence/adsorption_effects_v2/), [observed contrasts](../../evidence/adsorption_effects_v1/) and [water comparisons](../../evidence/adsorption_figure6_v2/) |
| 6 | [Capacity scores](capacity.csv) and [47 test partitions](../../evidence/original_capacity_validation_v2/). The pooled source score uses one prediction for each original observation. |
| S4 | [TOPSIS weight surfaces](../../evidence/topsis_surfaces_v1/) and [Pareto results](../../evidence/pareto_v1/) |
| S5 | [Paired contributions](../../evidence/paired_shap_v1/) and [condition counts](table_s5.csv) |
