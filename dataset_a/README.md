
# Ridge Regression Candidate Model Analysis

## 1. Project Overview

This analysis is part of the **IS 507 Fall 2026 Team 7** project, *What Makes a Game Last? Early Signals That Help Predict Long-Term Player Activity on Steam*.

This component evaluates a **Regularized Linear Regression (Ridge)** model using early player activity, game characteristics, genre indicators, and first-three-month announcement features to predict long-term player activity.

---

## 2. Research Objective

The goal of this analysis is to determine whether Ridge regression can improve prediction of the **M6/M1 player activity ratio** compared with a simple median baseline.

The analysis also examines model robustness by:

- Removing the **Early Decline** feature
- Restricting extreme `M6/M1` outcomes
- Comparing Ridge performance with the median baseline under different conditions

---

## 3. Target Variable

The primary target is:

`M6_retention = M6_AvgPlayers / M1_AvgPlayers`

This ratio measures aggregate player activity in **Month 6 relative to Month 1** after release.

> **Note:** This variable does not measure individual player retention.

---

## 4. Predictor Groups

The Ridge model includes:

- Early player activity features
- Game characteristics
- Genre indicators
- First-three-month announcement features
- Early Decline

---

## 5. Modeling and Evaluation

The model was evaluated using:

- **80/20 train-test split**
- **Random state:** `42`
- **Five-fold cross-validation**
- **Evaluation metric:** Mean Absolute Error (MAE)
- **Baseline:** Median prediction
- **Model:** Ridge regression with cross-validated alpha selection

The selected Ridge regularization parameter was:

`alpha = 10,000`

---

## 6. Main Results

| Model / Condition | Baseline MAE | Ridge MAE |
|---|---:|---:|
| Full Sample | 0.549 | 0.7641 |
| Without Early Decline | 0.549 | 0.7764 |
| M6/M1 &lt;= 2 | 0.3085 | 0.3059 |

### Full Sample

On the full test sample, Ridge regression **did not outperform the median baseline**.

- Baseline MAE: **0.549**
- Ridge MAE: **0.7641**

### Without Early Decline

Removing the Early Decline feature increased Ridge MAE from **0.7641** to **0.7764**.

This suggests that Early Decline provides **some predictive signal** within the Ridge model.

### Extreme-Value Robustness Check

After restricting the analysis to games with `M6/M1 &lt;= 2`, **4,755 games** remained.

- Baseline MAE: **0.3085**
- Ridge MAE: **0.3059**

Under this restricted condition, Ridge performed **slightly better than the baseline**.

---

## 7. Robustness and Interpretation

The Ridge model showed different performance under different evaluation conditions.

The substantial change in MAE after restricting `M6/M1` values above 2 suggests that model performance is **sensitive to extreme outcome values**.

However, the restricted analysis changes the evaluation population. Therefore, the `M6/M1 &lt;= 2` result should be treated as a **robustness check rather than the primary result**.

Another important consideration is that **Early Decline and the M6/M1 target both use Month 1 player activity in their formulas**. Part of their observed relationship may therefore be influenced by the shared denominator.

The model results represent **predictive associations rather than causal effects**.

---

## 8. Repository Structure

```text
dataset_a/
├── README.md
├── 14ridge_model.py
└── result/
    ├── ridge_summary_final.csv
    ├── ridge_coefficients_final.csv
    ├── ridge_predictions_final.csv
    ├── ridge_robustness_summary.csv
    ├── ridge_mae_comparison_final.png
    └── ridge_actual_vs_predicted_final.png
```

### File Description

- `14ridge_model.py` — Ridge regression modeling and robustness analysis
- `ridge_summary_final.csv` — Summary of Ridge model results
- `ridge_coefficients_final.csv` — Ridge regression coefficients
- `ridge_predictions_final.csv` — Actual and predicted values
- `ridge_robustness_summary.csv` — Robustness-check results
- `ridge_mae_comparison_final.png` — Baseline versus Ridge MAE comparison
- `ridge_actual_vs_predicted_final.png` — Actual versus predicted values

---
### Reproducibility

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib scikit-learn openpyxl
```

From the repository root, run:

```bash
cd dataset_a
python 14ridge_model.py
```

The script uses the original integrated dataset located at `dataset_b/data/final_analysis_dataset.xlsx` and saves its outputs to `dataset_a/result/`.

The file paths were updated during repository integration. The original modeling logic and research results were preserved, but the full analysis has not been rerun after integration.

## 9. Current Recommendation

### **Recommendation: Hold**

Based on the Ridge results alone, the current recommendation is **Hold**.

Ridge does not outperform the median baseline on the full sample, and its performance changes substantially when extreme `M6/M1` values are removed.

The restricted-sample result suggests that Ridge may perform better under certain conditions, but the improvement is small and is not sufficient to support broad use of the model.

> **This recommendation is provisional.**  
> The final team recommendation should be based on a fair comparison of all candidate methods using the same evaluation framework.

---

## 10. Limitations

- The `M6/M1` outcome is highly skewed and contains extreme values.
- The target ratio may be unstable when Month 1 player activity is small.
- Early Decline and the target share Month 1 player activity in their formulas.
- Ridge regression primarily models linear relationships.
- Predictive associations should not be interpreted as causal relationships.
- Results may not generalize to all Steam games outside the project sample.

---

## 11. Project Information

**Course:** IS 507 — Data, Statistical Models, and Information  
**Institution:** University of Illinois Urbana-Champaign  
**Semester:** Fall 2026  
**Team:** Team 7  
**Contribution:** Ridge regression modeling, baseline comparison, robustness analysis, and extreme-value sensitivity analysis.
