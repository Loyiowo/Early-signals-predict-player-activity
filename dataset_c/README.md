# Dataset C: Post-launch Announcements and Predictive Modeling

## 1. Project Overview

This analysis is part of the IS 507 Fall 2026 Team 7 project, *What Makes a Game Last? Early Signals That Help Predict Long-Term Player Activity on Steam*.

The project investigates whether early player activity, game characteristics, and post-launch announcements can help predict long-term player activity on Steam.

This component focuses on Steam announcement data collection, rule-based text classification, feature engineering, dataset integration, and predictive modeling.

## 2. Research Objectives

- Collect official Steam announcements for games released between 2020 and 2024.
- Classify announcements into meaningful categories.
- Construct game-level announcement features within the first 3, 6, and 12 months after release.
- Examine the relationship between early announcements and long-term player activity.
- Evaluate predictive models using early player activity, game characteristics, and announcement features.
- Assess model robustness through sensitivity analysis.

## 3. Data Sources

| Dataset | Description |
|---|---|
| Dataset A | Historical player activity |
| Dataset B | Game metadata and characteristics |
| Dataset C | Official Steam community announcements |

Dataset C was collected using the official Steam News API.

### Data Collection Summary

| Metric | Count |
|---|---:|
| Total games | 6,015 |
| Historical checkpoint records | 273,411 |
| Games with announcements | 5,390 |
| Games without available announcements | 624 |
| Games with access errors | 1 |
| Announcements within the first year | 85,142 |
| Final integrated analysis sample | 5,001 |

Historical checkpoint records include announcement records and collection-status placeholders.

### Data Availability

The historical Steam announcement dataset (approximately 663 MB) is not included in this repository due to GitHub's file size limit.

To reproduce the announcement analysis, obtain the historical dataset from the project team and place it in the following directory:

`dataset_c/01. rawdata/datasetC_steam_official_6015_checkpoint.csv`

## 4. Data Processing Pipeline

```text
Steam News API + Game Metadata
              |
              v
     Historical Data Snapshot
              |
              v
       Data Preprocessing
              |
              v
    Announcement Classification
              |
              v
 Classification Refinement and Validation
              |
              v
      Game-level Feature Engineering
              |
              v
       Dataset A + B + C Integration
              |
              v
       Exploratory Data Analysis
              |
              v
       Predictive Modeling
              |
              v
   Evaluation and Sensitivity Analysis
```

## 5. Announcement Classification

Announcements are classified using a rule-based, multi-label approach.

| Category | Description |
|---|---|
| Game Update | Patches, bug fixes, balance changes, and technical updates |
| New Content | New features, downloadable content, and gameplay additions |
| Event | In-game events, community activities, and livestreams |
| Promotion | Discounts, sales, and promotional activities |
| Other | Announcements not matched by the preceding categories |

An announcement may belong to multiple categories.

Following the midterm, the classification rules were refined through additional sample review and evaluated on a sample of 100 announcements. Announcements reviewed during the third refinement round were excluded from the validation sample.

### Classification Validation Results

| Metric | Midterm | Refined |
|---|---:|---:|
| Exact Match | 76.00% | 78.00% |
| Micro Precision | 77.67% | 79.61% |
| Micro Recall | 76.19% | 78.10% |
| Micro F1 | 76.92% | 78.85% |

The refined rules demonstrated modest improvements on the validation sample. However, classification performance varied across categories.

## 6. Predictive Modeling

### Target Variable

The primary target is defined as:

`M6_retention = M6_AvgPlayers / M1_AvgPlayers`

This ratio measures aggregate player activity in the sixth full calendar month relative to the first full calendar month after release. It does not measure individual player retention.

### Predictor Groups

- Early player activity
- Game characteristics
- Post-launch announcement features within the first three months

### Evaluation Framework

- 80/20 training and testing split
- 4,000 training games and 1,001 testing games
- Five-fold cross-validation
- Hyperparameter tuning using training data
- Mean Absolute Error (MAE)
- Median prediction baseline
- Random seed: 507

### Model Performance

| Model | CV MAE | Test MAE |
|---|---:|---:|
| Median Baseline | 0.6309 | 1.1031 |
| Ridge Regression | 0.7045 | 1.2469 |
| Random Forest | 0.7251 | 1.2673 |
| Log-transformed Ridge | 0.7380 | 3.0535 |
| Log-transformed Random Forest | 0.5884 | 1.0634 |
| Absolute-error Random Forest | **0.5689** | **1.0468** |

The absolute-error Random Forest was selected based on cross-validation performance before test evaluation.

It achieved a 9.82% reduction in cross-validation MAE and a 5.10% reduction in test MAE relative to the median baseline.

## 7. Key Findings

### Exploratory Analysis (H3)

Spearman rank correlations were calculated using the refined first-three-month announcement features across 5,001 games.

| Announcement Feature | Spearman Correlation | p-value |
|---|---:|---:|
| Total announcements | -0.044 | 0.002 |
| Game updates | -0.057 | < 0.001 |
| New content | -0.004 | 0.771 |
| Events | -0.007 | 0.600 |
| Promotions | -0.001 | 0.957 |

The Kruskal–Wallis test indicated significant differences across five update frequency groups (H = 25.025, p < 0.001). The median M6/M1 ratio decreased from 0.540 for games with 1–2 updates to 0.424 for games with 11 or more updates.

However, the observed correlations were very weak and do not establish causality. Refining the announcement classification rules did not materially change the findings.

### Predictive Modeling Findings

- Early player decline was the most important predictor in the selected model.
- Early player activity provided more predictive information than game characteristics or announcement frequency.
- Removing early player decline increased cross-validation MAE from 0.5689 to 0.6064.
- Removing announcement features produced a nearly identical cross-validation MAE of 0.5682.
- Refining announcement classification improved classification metrics but did not meaningfully improve downstream predictive performance.
- Reversing the target ratio to M1/M6 produced a larger relative improvement over its own baseline on the restricted training sample. However, it excluded games with zero sixth-month player activity and was not directly comparable to the primary target.

Overall, the selected model demonstrated modest predictive value, while announcement frequency provided limited additional predictive information under the current modeling framework.

### Extreme-Value Sensitivity

One game in the test set had an M6/M1 ratio of 580 and accounted for approximately 55.3% of the selected model's total absolute error.

This observation was retained in the primary evaluation. Excluding it from the error calculation resulted in approximate MAEs of 0.52 for the median baseline and 0.47 for the selected model, representing a reduction of about 10%.

This is a post hoc sensitivity analysis rather than a model retraining experiment.

## 8. Repository Structure

```text
dataset_c/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_announcement_analysis.ipynb
│   └── 03_predictive_modeling.ipynb
├── 01. rawdata/
├── 02. processeddata/
└── 03. results/
```

The data and results directories represent the expected local execution structure. Some files may not be included in the public repository due to file size or data-sharing restrictions.

## 9. Reproducibility

### Environment Setup

The original analysis was conducted using Python 3.9.13 and Jupyter Notebook in Visual Studio Code.

From the repository root:

```bash
cd dataset_c
pip install -r requirements.txt
```

### Required Input Files

| Directory | File |
|---|---|
| 01. rawdata/ | steam_games_2020_2024_6015.xlsx |
| 01. rawdata/ | datasetC_steam_official_6015_checkpoint.csv |
| 02. processeddata/ | datasetC_game_level_features.csv |
| 02. processeddata/ | final_analysis_dataset.xlsx |

### Execution Order

1. Run `01_data_collection.ipynb` to validate the historical data snapshot.
2. Run `02_announcement_analysis.ipynb` to reproduce classification, feature engineering, and dataset integration.
3. Run `03_predictive_modeling.ipynb` to reproduce model training, evaluation, and sensitivity analysis.

Run the notebooks from the `dataset_c/` directory or its `notebooks/` directory.

Live API collection is disabled by default:

```python
RUN_COLLECTION = False
```

The historical snapshot should be used to reproduce the reported research results because live API responses may change over time.

Full model training may require substantial computational time.

## 10. Limitations

- The sample is restricted to selected Steam games released between 2020 and 2024.
- Announcement classification relies on keyword-based rules and a limited validation sample.
- Announcement counts do not directly measure announcement quality or player engagement.
- The target ratio is sensitive to small first-month player counts and extreme observations.
- Early player decline and the target share the first-month player count as a denominator.
- Predictive associations should not be interpreted as causal relationships.
- External validation on games released after 2024 has not been conducted.

## 11. Project Information

**Course:** IS 507 — Data, Statistical Models, and Information

**Institution:** University of Illinois Urbana-Champaign

**Semester:** Fall 2026

**Team:** Team 7

**Contribution:** Dataset C collection, announcement classification, feature engineering, dataset integration, predictive modeling, and sensitivity analysis.

This repository is maintained for academic research and educational purposes.