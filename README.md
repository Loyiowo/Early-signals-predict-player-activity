# What Makes a Game Last?
### Early Signals That Help Predict Long-Term Player Activity on Steam

**IS 507 — Data, Statistical Models, and Information**  
University of Illinois Urbana-Champaign | Fall 2026  
**Team 7:** XiaoBei Fan, Ke Fu, PinChen Kuo

## Project Reports

- [Final Project Report (PDF)](report/Final_Report.pdf)
- [Midterm Project Report (PDF)](report/Midterm_Report.pdf)

---

## 1. Project Overview

Launching a successful game does not necessarily guarantee sustained player activity. For small game studios with limited resources, understanding which early signals are associated with long-term player activity can help inform post-launch decisions and resource allocation.

This project investigates whether early player activity, game characteristics, and post-launch announcements can help predict long-term player activity for Steam games released between 2020 and 2024.

We combine exploratory statistical analysis, regularized regression, and machine learning to evaluate the predictive value of these signals against a simple median baseline.

## 2. Research Questions

| Hypothesis | Research Focus |
|---|---|
| H1 | Are early player activity and early player decline associated with long-term player activity? |
| H2 | Do game characteristics, such as pricing model, play mode, Early Access status, and genre, explain differences in long-term player activity? |
| H3 | Are post-launch announcement frequency and announcement categories associated with long-term player activity? |

## 3. Data Sources

The project integrates three complementary datasets.

| Dataset | Description | Data Sources |
|---|---|---|
| A | Historical monthly concurrent player activity | SteamCharts |
| B | Game metadata, pricing, gameplay characteristics, and genres | Steam Storefront API, Steam AppReviews API, SteamSpy |
| C | Official post-launch announcements | Steam News API |

### Data Collection Summary

| Metric | Count |
|---|---:|
| Candidate Steam games scanned | Approximately 65,500 |
| Selected games released between 2020 and 2024 | 6,015 |
| Games excluded due to incomplete player history or invalid Month 1 player counts | 1,014 |
| Final integrated analysis sample | 5,001 |
| Historical announcement checkpoint records | 273,411 |
| Announcements within the first year after release | 85,142 |

The historical announcement checkpoint includes both announcement records and collection-status placeholders.

## 4. Target Variable and Features

### Target Variable

The primary target is the **M6/M1 player activity ratio**:

`M6_retention = M6_AvgPlayers / M1_AvgPlayers`

Month 1 and Month 6 refer to the first and sixth full calendar months after release, respectively.

- A ratio below 1 indicates lower player activity in Month 6.
- A ratio equal to 1 indicates unchanged player activity.
- A ratio above 1 indicates higher player activity in Month 6.

Although the dataset column is named `M6_retention`, this measure represents aggregate concurrent player activity rather than individual player retention.

### Predictor Groups

| Feature Group | Example Features |
|---|---|
| Early Player Activity | Month 1 average players, early player decline |
| Game Characteristics | Pricing model, genre, multiplayer support, Early Access status |
| Post-launch Announcements | Total announcements, game updates, new content, events, promotions |

Early player decline is calculated as:

`M1_M2_decline = (M1_AvgPlayers - M2_AvgPlayers) / M1_AvgPlayers`

Announcement features were constructed for the first 3, 6, and 12 months after release. Predictive modeling uses only the first-three-month announcement features.

## 5. Methodology

### Exploratory Statistical Analysis

- Spearman rank correlation for early player activity and announcement features.
- Mann–Whitney U tests for binary game characteristics.
- Descriptive comparisons across overlapping game genres.
- Kruskal–Wallis test for different update frequency groups.

### Predictive Modeling

Three complementary experiments were conducted:

| Experiment | Focus | Models |
|---|---|---|
| 1 | Ridge regression and robustness analysis | Ridge |
| 2 | Static game characteristics | Ridge, Lasso, Absolute-error Random Forest |
| 3 | Integrated predictive modeling | Ridge, Random Forest, Log-transformed Ridge, Log-transformed Random Forest, Absolute-error Random Forest |

All three experiments use an 80/20 train-test split, five-fold cross-validation, Mean Absolute Error (MAE), and a training-set median baseline.

The experiments use different random seeds (42, 92, and 507). Therefore, model performance is evaluated relative to each experiment's own baseline rather than directly comparing MAE across experiments.

## 6. Key Findings

### H1: Early Player Activity

Early player decline showed the strongest association with the M6/M1 ratio.

| Feature | Spearman Correlation | Significance |
|---|---:|---|
| Early player decline | -0.485 | p < 0.001 |
| Month 1 average players | -0.109 | p < 0.001 |

The median M6/M1 ratio decreased from approximately 0.86 to 0.21 across increasing early-decline quintiles.

However, early decline and the target ratio share Month 1 player activity as a denominator, which may contribute to their observed association.

**Conclusion:** H1 received the strongest support.

### H2: Game Characteristics

The three binary comparisons did not show statistically significant differences in the M6/M1 ratio.

| Comparison | p-value |
|---|---:|
| Free-to-play vs. Paid | 0.602 |
| Multiplayer vs. Single-player | 0.244 |
| Early Access vs. Direct Launch | 0.063 |

Descriptive differences were observed across genres, although genre categories overlap.

Static game characteristics provided more predictive value for player scale than for the relative player activity ratio.

**Conclusion:** The binary comparisons provided insufficient evidence to support H2.

### H3: Post-launch Announcements

Announcements were classified using a rule-based, multi-label approach into game updates, new content, events, promotions, and other announcements.

Following classification refinement, the results showed:

| Announcement Feature | Spearman Correlation | p-value |
|---|---:|---:|
| Total announcements | -0.044 | 0.002 |
| Game updates | -0.057 | < 0.001 |
| New content | -0.004 | 0.771 |
| Events | -0.007 | 0.600 |
| Promotions | -0.001 | 0.957 |

The Kruskal–Wallis test identified significant differences across update frequency groups (H = 25.025, p < 0.001).

However, the observed correlations were very weak, and announcement frequency did not provide meaningful additional predictive value in the integrated model.

**Conclusion:** H3 received limited support.

## 7. Predictive Modeling Results

### Experiment 1: Ridge Regression

| Evaluation Condition | Baseline MAE | Ridge MAE |
|---|---:|---:|
| Full sample | 0.5490 | 0.7641 |
| Without early decline | 0.5490 | 0.7764 |
| Restricted sample (M6/M1 ≤ 2) | 0.3085 | 0.3059 |

Ridge regression did not outperform the median baseline on the full sample. Its performance improved slightly relative to the baseline under the restricted evaluation condition.

The restricted result is treated as a robustness check rather than the primary result.

![Ridge Regression MAE Comparison](dataset_a/result/ridge_mae_comparison_final.png)

### Experiment 2: Static Game Characteristics

| Target | Baseline MAE | Random Forest MAE | MAE Reduction |
|---|---:|---:|---:|
| Raw M6/M1 ratio | 0.5778 | 0.5711 | 1.15% |
| Log-transformed M6/M1 ratio | 0.2529 | 0.2482 | 1.87% |
| Log-transformed Month 1 player scale | 1.7994 | 1.3044 | 27.51% |
| Log-transformed Month 6 player scale | 1.7176 | 1.2512 | 27.15% |

Static characteristics were more informative for predicting log-transformed player scale than relative player activity.

Initial price, achievement count, and supported language count were the three most important features for both player scale targets, together accounting for over 60% of Random Forest feature importance.

### Experiment 3: Integrated Predictive Modeling

| Model | Cross-validation MAE | Test MAE |
|---|---:|---:|
| Median Baseline | 0.6309 | 1.1031 |
| Ridge Regression | 0.7045 | 1.2469 |
| Random Forest | 0.7251 | 1.2673 |
| Log-transformed Ridge | 0.7380 | 3.0535 |
| Log-transformed Random Forest | 0.5884 | 1.0634 |
| **Absolute-error Random Forest** | **0.5689** | **1.0468** |

The absolute-error Random Forest was selected based on cross-validation performance before test evaluation.

It achieved:

- **9.82% reduction in cross-validation MAE**
- **5.10% reduction in test MAE**

Both improvements are relative to the median baseline within Experiment 3.

## 8. Robustness and Sensitivity Analysis

### Feature Importance and Ablation

Permutation importance identified early player decline as the most important predictor in the selected model, followed by Month 1 average player count.

| Model Configuration | Cross-validation MAE |
|---|---:|
| Final integrated model | 0.5689 |
| Without early decline | 0.6064 |
| Without announcement features | 0.5682 |
| With original announcement classification | 0.5688 |

Removing early decline reduced predictive performance, while removing announcement features produced nearly identical results.

### Announcement Classification Refinement

| Metric | Original Rules | Refined Rules |
|---|---:|---:|
| Exact Match Accuracy | 76.00% | 78.00% |
| Micro Precision | 77.67% | 79.61% |
| Micro Recall | 76.19% | 78.10% |
| Micro F1 | 76.92% | 78.85% |

The refined rules demonstrated modest improvements on a validation sample of 100 announcements. However, the sample size limits the strength of this evidence, and the refinement did not meaningfully improve downstream predictive performance.

### Extreme-Value Sensitivity

One game in Experiment 3's test set had an M6/M1 ratio of 580 and accounted for approximately 55.3% of the selected model's total absolute error.

This observation was retained in the primary evaluation.

Excluding it from the error calculation resulted in approximate MAEs of 0.52 for the baseline and 0.47 for the selected model, representing a reduction of about 10%.

This is a post hoc sensitivity analysis rather than a model retraining experiment.

## 9. Conclusion and Recommendation

The study provides three main findings:

1. Early player activity, particularly early player decline, was the most useful predictive signal.
2. Static game characteristics were more informative for predicting player scale than relative player activity.
3. Announcement frequency provided limited additional predictive value under the tested feature design.

### Recommendation: Hold

Although the integrated absolute-error Random Forest demonstrated modest predictive potential, further validation is needed before practical deployment.

Small game studios could monitor early player decline as a warning signal, but the model should not be used as the sole basis for resource allocation or post-launch investment decisions.

The findings represent predictive associations and should not be interpreted as causal effects.

## 10. Repository Structure

```text
Early-signals-predict-player-activity/
├── README.md
├── dataset_a/
│   ├── README.md
│   ├── 14ridge_model.py
│   └── result/
├── dataset_b/
│   ├── README.md
│   ├── 01_dataCollect.py
│   ├── 02_dataProcess.py
│   ├── 03_M6RetentionPredict.py
│   ├── data/
│   └── result/
├── dataset_c/
│   ├── README.md
│   ├── requirements.txt
│   ├── 01. rawdata/
│   ├── 02. processeddata/
│   ├── 03. results/
│   └── notebooks/
└── report/
    ├── Midterm_Report.pdf
    └── Final_Report.pdf
```

### Detailed Analysis

| Component | Documentation | Results |
|---|---|---|
| Dataset A — Ridge Regression | [README](dataset_a/README.md) | [Results](dataset_a/result/) |
| Dataset B — Static Game Characteristics | [README](dataset_b/README.md) | [Results](dataset_b/result/) |
| Dataset C — Announcements and Integrated Modeling | [README](dataset_c/README.md) | [Results](dataset_c/03.%20results/) |

## 11. Reproducibility

### Clone the Repository

```bash
git clone https://github.com/Loyiowo/Early-signals-predict-player-activity.git
cd Early-signals-predict-player-activity
```

### Environment Setup

The project uses Python and Jupyter Notebook. The main dependencies include:

- pandas
- numpy
- scikit-learn
- scipy
- matplotlib
- seaborn
- requests
- openpyxl
- joblib
- Jupyter

Install the general dependencies using:

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn requests openpyxl joblib jupyter
```

The original analyses were conducted in different Python environments. Refer to each component's README for additional environment details.

### Dataset A

From the repository root:

```bash
cd dataset_a
python 14ridge_model.py
```

The script reads the original integrated dataset from `dataset_b/data/` and writes results to `dataset_a/result/`.

### Dataset B

From the repository root:

```bash
cd dataset_b
python 02_dataProcess.py
python 03_M6RetentionPredict.py
```

The historical metadata snapshot is included. Running `01_dataCollect.py` is optional and may retrieve different metadata from live APIs.

### Dataset C

From the repository root:

```bash
cd dataset_c
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in the following order:

1. `01_data_collection.ipynb`
2. `02_announcement_analysis.ipynb`
3. `03_predictive_modeling.ipynb`

### Data Availability

The historical Steam announcement dataset is approximately 663 MB and is not included in the repository due to GitHub's file size limit.

To reproduce the complete announcement processing pipeline, obtain the historical dataset from the project team and place it at:

```text
dataset_c/01. rawdata/datasetC_steam_official_6015_checkpoint.csv
```

Processed datasets, model predictions, and exported research results are included in the repository.

Historical data snapshots should be used when reproducing the reported results because live API responses may change over time.

The repository preserves the original research outputs. Full end-to-end execution after repository integration has not been independently verified.

## 12. Limitations and Future Work

- **Sample selection:** The selected games may not represent all Steam games, particularly low-visibility indie releases.
- **Target measurement:** The M6/M1 ratio measures aggregate player activity rather than individual retention.
- **Extreme values:** Small Month 1 player counts can produce unusually large target ratios.
- **Shared denominator:** Early player decline and the target ratio both depend on Month 1 player activity.
- **Metadata timing:** Some game characteristics reflect collection-time metadata rather than exact launch-day values.
- **Announcement classification:** Keyword-based classification and a limited validation sample may introduce measurement errors.
- **Announcement measurement:** Announcement frequency does not capture content quality, player engagement, or the context of updates.
- **Evaluation consistency:** Different random splits limit direct comparisons across the three experiments.
- **Generalizability:** External validation on games released after 2024 has not been conducted.

Future research could evaluate alternative target definitions, improve announcement classification, incorporate richer announcement content features, and validate the models using newer Steam releases.

## 13. Team Contributions

| Team Member | Main Contributions |
|---|---|
| XiaoBei Fan | Historical player activity analysis, Ridge regression, baseline comparison, and robustness analysis |
| Ke Fu | Static game metadata collection, exploratory statistical analysis, feature engineering, and predictive modeling |
| PinChen Kuo | Announcement data collection, classification refinement, feature engineering, dataset integration, predictive modeling, and sensitivity analysis |

## 14. Data Source Links

- [SteamCharts](https://steamcharts.com/)
- [SteamSpy](https://steamspy.com/)
- [Steam Store](https://store.steampowered.com/)
- [Steam Web API Documentation](https://partner.steamgames.com/doc/webapi)

---

This repository was developed for academic research and educational purposes as part of IS 507 at the University of Illinois Urbana-Champaign.