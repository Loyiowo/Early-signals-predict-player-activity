# Dataset B: Static Game Metadata, Exploratory Analysis, and Predictive Modeling

## 1. Project Overview

This analysis is part of the IS 507 Fall 2026 Team 7 project, *What Makes a Game Last? Early Signals That Help Predict Long-Term Player Activity on Steam*.

The project investigates whether early player activity, static game characteristics, and post-launch announcements can help predict long-term player activity on Steam.

This component focuses on pre-launch static game metadata collection, exploratory statistical testing across game attributes and genres, leakage-free feature engineering, and predictive modeling using exclusively pre-launch product features.

## 2. Research Objectives

* Collect official Steam Storefront metadata and SteamSpy community tags for games released between 2020 and 2024.
* Examine bivariate differences in six-month player retention (`M6_retention`) across pricing models, play modes, Early Access status, and primary genres (H2).
* Engineer a pure pre-launch static feature set (25 features) completely isolated from post-launch player counts and announcement signals.
* Evaluate regularized linear models (Ridge, Lasso) and L1-loss Random Forest models against median prediction baselines across retention ratios and player scale targets.
* Quantify the independent predictive power of static product attributes without denominator-sharing artifacts.

## 3. Data Sources

| Dataset | Description |
| --- | --- |
| Dataset A | Historical monthly concurrent player activity (SteamCharts) |
| Dataset B | Static game metadata, pricing, modes, and tags (Steam Storefront API, AppReviews API, SteamSpy) |
| Dataset C | Official Steam community announcements (Steam News API) |

Dataset B was collected via automated Python scripts querying the Steam Storefront API, Steam AppReviews API (for earliest playable year verification), and SteamSpy API.

### Data Collection & Filtering Summary

| Metric | Count |
| --- | --- |
| Candidate Steam games scanned (2020–2024 window) | ~65,500 |
| Top owned games retained for metadata & tracking | 6,015 |
| Dropped due to missing/incomplete 12-month history or `M1 <= 0` | 1,014 |
| Final integrated analysis sample | 5,001 |
| Training / Testing split (80% / 20%, seed = 92) | 4,000 / 1,001 |

## 4. Data Processing Pipeline

```text
SteamSpy Candidate IDs + Steam Storefront & AppReviews APIs
                             |
                             v
      2020–2024 Release & Early Access Window Filtering
                             |
                             v
       Static Metadata & Tag Extraction (Dataset B)
                             |
                             v
         Integration with Dataset A & Dataset C
                             |
                             v
  Exploratory Data Analysis & Mann-Whitney U Tests (H2)
                             |
                             v
   Leakage-Free Static Feature Engineering (25 Features)
                             |
                             v
    Predictive Modeling (Ridge, Lasso, L1 Random Forest)
                             |
                             v
     Test Set Evaluation & Feature Importance Export

```

## 5. Exploratory Data Analysis (Hypothesis H2)

Non-parametric two-sided Mann-Whitney U tests were conducted on the full sample ($N = 5,001$) to evaluate whether static game characteristics explain differences in median `M6_retention` (`M6_AvgPlayers / M1_AvgPlayers`):

| Dimension | Group A vs. Group B | Sample Size ($N_A$ / $N_B$) | Median (A vs. B) | Mann-Whitney $p$-value | Significant ($p < 0.05$) |
| --- | --- | --- | --- | --- | --- |
| Pricing Model | Free-to-Play vs. Paid | 727 / 4,274 | 0.507 vs. 0.500 | 0.6020 | No |
| Play Mode | Multiplayer vs. Single-player | 1,553 / 3,448 | 0.508 vs. 0.500 | 0.2440 | No |
| Release Strategy | Early Access vs. Direct Launch | 418 / 4,583 | 0.440 vs. 0.500 | 0.0630 | No |

* **Multi-Label Genre Analysis ($N \ge 10$):** After excluding non-game software applications (e.g., *Utilities*, *Animation & Modeling*) and store status labels (*Early Access*, *Free to Play*), median retention varies across overlapping genres, ranging from higher medians in **Sports** (`0.681`) and **Casual** (`0.542`) to lower medians in **RPG** (`0.449`) and **Adventure** (`0.458`).

## 6. Predictive Modeling

### Target Variables

To evaluate both relative retention and absolute player scale while addressing right-skewed outliers, four target variables were modeled:

1. **Raw Retention Ratio:** `M6_retention = M6_AvgPlayers / M1_AvgPlayers`
2. **Log Retention Ratio:** `log1p(M6_retention)`
3. **Launch Player Scale:** `log1p(M1_AvgPlayers)`
4. **Six-Month Player Scale:** `log1p(M6_AvgPlayers)`

### Predictor Group (Static Pre-Launch Features Only)

All post-launch metrics (`M1_AvgPlayers`, `M1_M2_decline`, and 3-month announcement counts) were strictly excluded to eliminate denominator-sharing effects and isolate pre-launch predictive power:

* **Multi-hot Genre Dummies (10 features):** Pure game genres appearing $\ge 10$ times in the training set (`Action`, `Adventure`, `Casual`, `Indie`, `Massively Multiplayer`, `Racing`, `RPG`, `Simulation`, `Sports`, `Strategy`).
* **Binary Gameplay & Feature Flags (9 features):** `is_free`, `is_early_access`, `is_singleplayer`, `is_multiplayer`, `is_coop`, `tag_roguelike`, `tag_sandbox_building`, `has_workshop`, `has_full_controller`.
* **Pricing, Localization & Content Volume (6 features):** `initial_price_usd`, `release_year`, `ea_span_years`, `language_count`, `log1p_dlc_count`, `log1p_achievement_count`.

### Evaluation Framework

* 80/20 train/test split (`random_state=92`: 4,000 training games, 1,001 testing games)
* Strict leakage prevention: genre frequency thresholds, missing value median imputations, and `StandardScaler` transformations fit exclusively on training folds
* Five-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) for hyperparameter tuning
* Random Forest configured with L1 loss (`criterion="absolute_error"`) to align directly with the Mean Absolute Error (MAE) metric and resist extreme right-skewed outliers
* Evaluated against the training-set median baseline on the held-out test set

### Model Performance (Test Set, $N = 1,001$)

| Target / Task | Baseline Test MAE | Ridge Test MAE | Lasso Test MAE | Random Forest (L1) Test MAE | Beats Baseline | Relative MAE Reduction |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Raw Retention Ratio (`M6/M1`) | 0.5778 | 0.9456 | 0.7949 | **0.5711** | Yes | **1.15%** |
| 2. Log Retention Ratio (`log1p(M6/M1)`) | 0.2529 | 0.2593 | 0.2597 | **0.2482** | Yes | **1.87%** |
| 3. Launch Scale (`log1p(M1_AvgPlayers)`) | 1.7994 | 1.3823 | 1.3824 | **1.3044** | Yes | **27.51%** |
| 4. 6-Month Scale (`log1p(M6_AvgPlayers)`) | 1.7176 | 1.3144 | 1.3154 | **1.2512** | Yes | **27.15%** |

## 7. Key Findings

* **Strong Predictive Power for Player Scale:** Pre-launch static attributes strongly predict absolute player volume, reducing test MAE by **27.51%** for Month 1 scale (`1.7994` to `1.3044`) and **27.15%** for Month 6 scale (`1.7176` to `1.2512`).
* **Top Static Drivers of Player Volume:** Across both M1 and M6 scale models, **initial price (`initial_price_usd`)**, **achievement count (`log1p_achievement_count`)**, and **supported language count (`language_count`)** are the top three predictors (accounting for over 60% of Random Forest feature importance), all positively associated with larger player bases.
* **Modest Nonlinear Signal for Retention Ratio:** Using L1-loss Random Forest, static attributes consistently outperform the median baseline on both raw retention (`-1.15%` MAE) and log-transformed retention (`-1.87%` MAE), whereas regularized linear models fail to beat the baseline due to extreme right-tail variance.
* **Content Expansion & UGC Support Retention:** In the log-retention model, **DLC count (`log1p_dlc_count`)** and **Steam Workshop support (`has_workshop`)** exhibit positive associations with retention, whereas higher initial price (`initial_price_usd`) and single-player-only design (`is_singleplayer`) show negative associations—indicating that high-priced single-player titles attract large launch audiences that churn faster after completion.
* **Complementarity with Post-Launch Signals:** While static product design shapes initial audience scale, its limited standalone lift on retention ratio confirms that early post-launch player trajectory (`M1_M2_decline`) is indispensable for forecasting long-term retention.

## 8. Repository Structure (`dataset-b-analysis` Branch)

```text
Early-signals-predict-player-activity/
├── .gitignore
├── 01_dataCollect.py
├── 02_dataProcess.py
├── 03_M6RetentionPredict.py
├── data/
│   ├── final_analysis_dataset.xlsx
│   └── steam_games_2020_2024_all.xlsx
└── result/
    ├── dim1_free_vs_paid.png
    ├── dim2_multiplayer_vs_singleplayer.png
    ├── dim3_early_access_vs_nonea.png
    ├── dim4_genre_retention.png
    ├── eda_static_features_summary.xlsx
    └── static_features_results.xlsx

```

## 9. Reproducibility

### Environment Setup

The analysis was conducted using Python 3.12 in PyCharm. Required libraries include `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `requests`, and `openpyxl`.

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn requests openpyxl

```

### Execution Order

1. **`01_dataCollect.py`** *(Optional — historical snapshot already provided in `data/`)*: Queries SteamSpy, Steam Storefront, and Steam AppReviews APIs with rate-limiting and incremental Excel checkpointing to collect 2020–2024 static game metadata.
2. **`02_dataProcess.py`**: Runs non-parametric Mann-Whitney U tests across binary static attributes and genres, generates publication-ready boxplots/bar charts (`dim1`–`dim4`), and exports `result/eda_static_features_summary.xlsx`.
3. **`03_M6RetentionPredict.py`**: Executes the 80/20 split, leakage-free static feature engineering, 5-fold cross-validation hyperparameter tuning (Ridge, Lasso, L1 Random Forest), test-set evaluation, and exports `result/static_features_results.xlsx`.

## 10. Limitations

* **Sample Selection:** Restricted to the top 6,015 Steam games (2020–2024) ranked by SteamSpy estimated owners with complete 12-month player history (`N = 5,001`), which may not generalize to low-visibility indie releases.
* **Static Snapshot:** Storefront tags, DLC counts, and achievement counts reflect metadata at collection time rather than exact launch-day values.
* **Ratio Sensitivity:** `M6_retention` exhibits extreme right skewness when `M1_AvgPlayers` is very small, limiting linear model stability.
* **Associational Scope:** Feature importances and regression coefficients capture predictive associations rather than causal effects.
* **Temporal Generalization:** Out-of-sample testing on games released after 2024 has not been conducted.

## 11. Project Information

**Course:** IS 507 — Data, Statistical Models, and Information

**Institution:** University of Illinois Urbana-Champaign

**Semester:** Fall 2026

**Team:** Team 7 (XiaoBei Fan, Ke Fu, PinChen Kuo)

**Contribution (Ke Fu):** Dataset B static metadata collection, exploratory statistical analysis (H2), leakage-free static feature engineering, predictive modeling (Ridge, Lasso, L1 Random Forest), and result visualization/export.

This repository is maintained for academic research and educational purposes.
