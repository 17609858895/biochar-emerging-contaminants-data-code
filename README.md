# Predicting Differences in Micropollutant Removal between Biochars across Water Matrices and Operating Conditions

This repository contains data, code, held-out predictions and numerical results for the article and its Supporting Information. The analysis estimates both the difference in removal between two biochars and the loss of removal when a prediction leads to the poorer choice.

**[Numerical results](analysis/results/water/)** · **[Table 1](analysis/results/water/table_3.csv)** · **[Table S8](analysis/results/water/water_gains.csv)** · **[Table S10](analysis/results/water/table_s11.csv)** · **[Figure 2 data](analysis/results/water/matched_gains.csv)** · **[Reconstruction code](analysis/scripts/water_results.py)**

## Reproduce the results

Use Python 3.12 and run the commands from the repository root. The numerical checks below use only NumPy, pandas and the standard library. The calculation reads the saved predictions and split assignments directly.

```bash
python -m pip install numpy==1.26.4 pandas==2.2.2
python verify_release.py
python analysis/scripts/water_results.py --check
```

The first check verifies the SHA-256 checksums of the distributed files. The second independently reconstructs the training-pair means, checks all 100 grouped outer folds used in the repeated comparisons, verifies the four condition identities in each water match and compares all 23 generated tables with their saved values. To rewrite the tables, omit `--check`.

```bash
python analysis/scripts/water_results.py
```

For figure generation, model fitting and the additional checks, install the full environment. The original analysis used Python 3.12.3. See [software versions](docs/software_versions.json) and [requirements](requirements.txt).

```bash
python -m pip install -r requirements.txt
python analysis/scripts/verify_full24_data_lineage.py
python analysis/scripts/verify_static_diagnostics_full24.py
python analysis/scripts/verify_topsis_surfaces.py
```

These three checks reconstruct the links to the original records, the eligible comparisons and the TOPSIS selections. They write their reports, so run the release checksum check first.

## Reading the results

The 3,757 source observations represent 1,348 harmonized conditions. Removing powdered activated carbon and zero contact times leaves 1,279 conditions from seven publications. Six contribute the 559 comparisons of eight biochar pairs. Observations can share measurements and time series. The ten partitions reuse observations.

| Validation design | Point | Contrast | TOPSIS |
|---|---:|---:|---:|
| Operating conditions, 10 partitions | +3.28 | +3.57 | +3.33 |
| Chemical contexts, 10 partitions | −0.88 | −1.81 | −0.49 |
| Chemical contexts, 8 with complete coverage | −0.53 | −1.93 | +0.10 |

Each entry is the median across partitions of the training-pair mean's contrast MAE minus the rule's contrast MAE, in percentage points (pp). Positive values indicate a smaller prediction error. Actual loss from choosing the poorer material is a separate outcome. In every operating-condition partition, all three rules estimated the magnitude more accurately and incurred slightly greater selection loss than the training-pair mean.

**Common comparisons in Fig. 2a,f and Table S10.** The training-pair mean is computed within each outer training set. Context partition 91 lacks training observations for P2 and partition 211 lacks them for P1. For each rule and the baseline, the calculation retains the same [517 and 512 queries](analysis/results/water/pair_coverage.csv), respectively. It averages errors within operating blocks, across blocks within pairs, across pairs within sources and finally across sources. The other 18 grouped partitions have 559 comparisons each. With a whole publication withheld, no training-pair mean is available.

The [earlier version](https://github.com/17609858895/biochar-emerging-contaminants-data-code/tree/54a75e3c175d71d1eb9e80d15813238229dad5b7) compared different sets of queries in those two partitions. The current [repeated comparisons](analysis/evidence/reviewer_validation_v1/repeated_rule_comparisons.csv) use the same queries for both sides and include loss reductions. The underlying fits, observations and test assignments are unchanged. The original strategy-specific [metrics](analysis/evidence/reviewer_validation_v1/expanded_rule_metrics_pp.csv) retain each strategy's own coverage for diagnostic use. Direct subtraction of those columns would compare different populations. Point MAE and pooled R² in the repeated comparison file refer to individual conditions. The query counts apply to the contrast and choice outcomes.

**Water comparisons in Fig. 3i and Table S8.** The [119 complete matches](analysis/evidence/adsorption_figure6_v2/material_water_four_condition_comparisons.csv) contain both materials measured in both waters. The calculation averages contact times within blocks, then weights the blocks equally. For P5 in S18, all 44 measurements and all 23 block means showed a smaller advantage of NaOH-activated spent coffee waste over pristine biochar in secondary effluent than in lake water. The mean decreases were 12.31 pp for DCF, 8.90 pp for IBU and 8.64 pp for NPX. The secondary-effluent evidence comes from one publication. The compilation classifies these comparisons as single-solute tests. P6–P8 share measurements in S19. In P8 the signed difference is pristine minus magnetic biochar. A decrease therefore indicates a larger advantage for magnetic biochar.

## Find the tables and figures

The [results guide](analysis/results/water/README.md) links each article number to the original data files and explains the signs and weights. The analysis scripts keep their original filenames and plot IDs. For example, Table 1 comes from `table_3.csv` and Fig. 1 comes from `Fig03`.

Run the [export script](analysis/scripts/export_article.py) to copy the 12 result CSVs into `analysis/article/` with names such as `Table_1.csv` and `Table_S8.csv`. The index `tables.csv` gives the source path and SHA-256 digest for each file. For Tables S1 and S5, it lists the source fields and model settings.

```bash
python analysis/scripts/export_article.py
python analysis/scripts/export_article.py --check
```

To render the figures, install the full environment above and run these commands. The plotting scripts write PNGs and PDFs under `analysis/figures/water/`. The last two commands copy and verify the 11 PNGs under their article numbers in `analysis/article/`, alongside `figures.csv` and the tables.

```bash
python analysis/scripts/plot_panel_integration.py
python analysis/scripts/plot_reviewer_controls.py
python analysis/scripts/plot_adsorption_effects.py
python analysis/scripts/plot_capacity_validation.py
python analysis/scripts/plot_paired_shap.py
python verify_release.py --figures
python analysis/scripts/export_article.py --figures
python analysis/scripts/export_article.py --figures --check
```

| Article figure | Plot directory | Script | Subject |
|---|---|---|---|
| 1 | `Fig03` | `plot_panel_integration.py --only 3` | Material comparisons |
| 2 | `Fig04` | `plot_reviewer_controls.py` | Common comparisons and input controls |
| 3 | `Fig05` | `plot_adsorption_effects.py` | Operating conditions and water matrices |
| S1 | `Fig01` | `plot_panel_integration.py --only 1` | Data and eligible comparisons |
| S2 | `FigS01` | `plot_panel_integration.py --only s1` | Model diagnostics |
| S3 | `FigS03` | `plot_panel_integration.py --only s3` | Comparison of 24 methods |
| S4 | `Fig02` | `plot_panel_integration.py --only 2` | Transfer across groups |
| S5 | `FigS04` | `plot_panel_integration.py --only s4` | TOPSIS weight sensitivity |
| S6 | `FigS02` | `plot_panel_integration.py --only s2` | Additional material pairs |
| S7 | `FigS05` | `plot_paired_shap.py` | Predictor contributions and support |
| S8 | `Fig06` | `plot_capacity_validation.py` | Capacity benchmark |

The export script checks the source files and copies against the release checksums. The [image checksums](docs/figure_checksums.json) refer to PNGs rendered on Windows with Arial. Other fonts, plotting libraries or operating systems can change image bytes even when numerical results agree. If any PNG differs, the script stops before copying the images. The original plots remain in their directories.

## Benchmark and further analyses

The original experimental observations are in [dataset](dataset/). The [processed conditions and record map](analysis/data/), [prediction files, splits and model settings](analysis/evidence/) and [scripts](analysis/scripts/) are included. Earlier intermediate summaries remain available to reproduce related analyses. The [original environment checks](docs/upload_validation.json) describe the first release. Use the commands above to verify the current results.

The 24 regression methods have 45 candidate configurations. Inner point MAE selects one configuration per method. Point, Contrast and TOPSIS then choose among these representatives. To reassemble the grouped analyses from saved predictions, run the following commands in a separate copy. They may overwrite derived results.

```bash
python analysis/scripts/summarize_model24_topsis.py
python analysis/scripts/full24_analysis.py
python analysis/scripts/summarize_pareto_24.py
python analysis/scripts/reviewer_summaries.py
```

The last command also regenerates the matched comparisons and water tables. The original three-seed benchmark resumes from existing checkpoints.

```bash
python analysis/scripts/run_model24_topsis.py --seed 11 --jobs 6
python analysis/scripts/run_model24_topsis.py --seed 23 --jobs 6
python analysis/scripts/run_model24_topsis.py --seed 47 --jobs 6
```

The supplementary runs use `reviewer_repeated_validation.py`, `reviewer_input_sensitivity.py` and `original_capacity_validation.py`. The supplied checkpoints allow reuse of model fits. Full training from scratch requires separate resources. The earliest raw-data aggregation script is unavailable. The harmonized inputs, record map and independent lineage checks are provided.

`paired_shap.py` and `conditional_operational_ale.py` perform 30 LightGBM refits and 15 selected-model refits, respectively, and check agreement with the saved predictions. Native LightGBM contributions are used for TreeSHAP. The pH responses are evaluated at 25 °C and temperature responses at pH 7. SHAP describes fitted-model contributions. Partition ranges describe sensitivity to splitting. The capacity analysis reconstructs a published design with the available data.

## Data source

The experimental data accompany Jaffari et al., *Chemical Engineering Journal* **466** (2023), 143073, [DOI 10.1016/j.cej.2023.143073](https://doi.org/10.1016/j.cej.2023.143073). The supplied source files retain their original terms and attribution. This repository assigns no additional reuse license. Source identifiers are candidate publication mappings.
