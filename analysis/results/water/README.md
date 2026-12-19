# Guide to the numerical results

All removal differences and errors are in percentage points (pp). Capacity has units of mg/g. The tables retain precision so that differences can be calculated before rounding. Blank cells indicate unavailable or inapplicable quantities.

## Tables

The links below use the original filenames read by the analysis scripts. From the repository root, run `python analysis/scripts/export_article.py` for copies named by article number in `analysis/article/`. The index `tables.csv` records paths relative to the repository root, names of exported copies and SHA-256 digests. A blank copy name identifies a source file. Tables S1 and S5 describe fields and model settings across several files.

| Article item | Numerical inputs and summaries |
|---|---|
| Table 1 | [Reference partition](table_3.csv), seed 11. The last rule omits selection loss from TOPSIS. |
| Table S1 | [Source fields](../../../dataset/Raw_data.csv), [condition variables](../../data/condition_data.csv) and [record map](../../data/raw_to_condition.csv). |
| Table S2 | [Predictors and response](table_1.csv). The display spelling “Competitive” corresponds to the original category “Competative”. The models use the original label. |
| Table S3 | [Coverage by publication](table_s2.csv). Source codes such as SI_ref_18 correspond to S18. |
| Table S4 | [Eight material pairs](table_2.csv). Positive means greater removal by material a. |
| Table S5 | [Candidate settings](table_s3.csv), [fixed parameters](../../evidence/full24_v5/full_estimator_parameters.json) and [estimator definitions](../../scripts/model24_registry.py). |
| Table S6 | [Criterion omissions and source omissions](table_s4.csv). Rows for a criterion show medians over three primary partitions. The source rows give the range of model minus Pair mean when each of six publications is omitted in turn at seed 11. |
| Table S7 | [Observed pH and temperature levels](table_s5.csv). |
| Table S8 | [Changes between waters](water_gains.csv) and [block means](water_blocks.csv). |
| Table S9 | [Condition and comparison coverage](table_s8.csv). Shared conditions are counted once. |
| Table S10 | [Partition summaries](table_s11.csv), [individual gains](matched_gains.csv), [scores](matched_scores.csv) and [coverage](pair_coverage.csv). |
| Table S11 | [Within-pair performance](table_s6.csv). Each query receives equal weight within a pair. |
| Table S12 | [Median performance across three partitions](table_s7.csv) for the five input variants. |
| Table S13 | [Matched pH and temperature counts](table_s9.csv) by pollutant. |

## Paired predictions

The stored names `exact`, `broad` and `source` denote operating-condition, chemical-context and publication holdout. `History` denotes the training-pair mean. The contrast is removal by material a minus removal by b. A prediction of zero selects a. Constant and Operations give both materials the same prediction because all inputs to each baseline match within every pair. The calculation sets these contrasts to exactly zero before scoring, so floating-point rounding in the point predictions cannot break a tie. `wrong` counts incorrect decisions. The loss is the absolute observed difference for an incorrect decision and zero otherwise. The averages of absolute error and loss give equal weight to sources, pairs within sources, operating blocks within pairs, and observations within blocks.

Each row of [matched_gains.csv](matched_gains.csv) reports a rule and a partition. The fields `gain_pp` and `loss_reduction_pp` equal Pair mean minus the rule on the same comparisons. The fields `wrong_mean` and `wrong_rule` are unweighted counts. [Table S10](table_s11.csv) uses within-partition differences before taking medians. The complete-coverage subset includes only partitions with all 559 comparisons. The [conditional intervals for Fig. 1](../../evidence/full24_v5/conditional_block_resampling.csv) use the opposite sign, model minus Pair mean, and are stored as fractions. Multiply by 100 to obtain pp.

## Further comparisons

- [Shared P1 observation](shared_p1.csv). The same PB800 condition matches two PB600 conditions with different recorded nitrogen contents. These two comparisons share an operating block.
- [Outer error rankings](outer_error_ranks.csv). Section 3.3 compares the ranks of 24 methods on individual and paired errors within each partition. Fig. S4c compares inner and outer ranks for a given metric.
- [Mean removal differences](context_pair_means.csv). For the reference context partition, the TOPSIS bias is the predicted mean minus the observed mean with equal weight per operating block. Table S11 gives each comparison equal weight within its pair.
- [Incorrect choices](context_wrong_choices_23.csv). In context partition 23, the Contrast rule made all seven errors on P1. The weighted loss increase in [Fig. 2f](matched_gains.csv) also includes correct choices with zero loss.

## Changes between waters

For each row of [water_gains.csv](water_gains.csv), `first` and `second` give mean signed removal advantages in the first and second waters. For P5 the waters are lake water and secondary effluent. For P6–P8 they are groundwater and lake water. `change_a` and `change_b` give second minus first removal for each material. Their difference, `change`, equals the change in advantage. `matches` and `lower_matches` count tests before time averaging. `blocks` and `lower_blocks` count groups after time averaging. Negative changes indicate a smaller signed advantage in the second water.

The four measurements for every comparison can be traced through [condition identifiers](../../evidence/adsorption_figure6_v2/material_water_four_condition_comparisons.csv). Fig. 3f uses [material-specific matches](../../evidence/adsorption_figure6_v2/pollutant_water_responses.csv). Fig. 3i and Table S8 require the complete four measurements in a comparison. The two panels can therefore have different denominators.

## Figure data

The [plotting commands](../../../README.md#find-the-tables-and-figures) give the plot directory for each article figure. Once the figures are rendered, `python analysis/scripts/export_article.py --figures` also copies the PNGs by article number.

| Article figures | Files and directories |
|---|---|
| 1, S4, S6 | [Transfer, pair-level and block-resampling results](../../evidence/full24_v5/) and [within-pair metrics](../../evidence/reviewer_validation_v1/query_agreement.csv) |
| 2 | [Matched gains](matched_gains.csv), [input controls](../../evidence/reviewer_validation_v1/input_sensitivity.csv) and [profile permutations](../../evidence/reviewer_validation_v1/profile_permutation_metrics.csv) |
| 3 | [Conditional effects](../../evidence/adsorption_effects_v2/), [observed contrasts](../../evidence/adsorption_effects_v1/) and [water comparisons](../../evidence/adsorption_figure6_v2/) |
| S1, S2, S3 | [Eligible conditions, fixed pairs and individual model results](../../evidence/model24_topsis_v1/) |
| S5 | [TOPSIS weight surfaces](../../evidence/topsis_surfaces_v1/) and [Pareto results](../../evidence/pareto_v1/) |
| S7 | [Paired contributions](../../evidence/paired_shap_v1/) and [condition counts](table_s5.csv) |
| S8 | [Capacity scores](capacity.csv) and [47 test partitions](../../evidence/original_capacity_validation_v2/). The pooled source score uses one prediction for each original observation. |
