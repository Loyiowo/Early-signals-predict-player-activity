import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_excel("../dataset_b/data/final_analysis_dataset.xlsx")

print("=" * 60)
print("IS507 PROJECT 7 - RIDGE REGRESSION")
print("=" * 60)

print("Dataset shape:", df.shape)


# ============================================================
# 2. TARGET
# ============================================================

# The dataset column is called M6_retention,
# but the more accurate name is M6/M1 player activity ratio.

TARGET = "M6_retention"

df = df.dropna(subset=[TARGET]).copy()

y = df[TARGET].astype(float)


# ============================================================
# 3. NUMERIC / BINARY FEATURES
# ============================================================

base_features = [

    # Early Performance
    "M1_AvgPlayers",
    "M1_M2_decline",

    # Game Characteristics
    "is_free",
    "is_early_access",
    "is_singleplayer",
    "is_multiplayer",
    "is_coop",

    # First 3 Months Announcements
    "announcements_3m",
    "game_update_3m",
    "new_content_3m",
    "event_3m",
    "promotion_3m"
]

X_base = df[base_features].copy()


# Convert boolean / text boolean to 1 and 0
for col in X_base.columns:

    if X_base[col].dtype == "bool":

        X_base[col] = X_base[col].astype(int)

    elif X_base[col].dtype == "object":

        X_base[col] = X_base[col].replace({

            "True": 1,
            "False": 0,

            "TRUE": 1,
            "FALSE": 0,

            "true": 1,
            "false": 0

        })

        X_base[col] = pd.to_numeric(
            X_base[col],
            errors="coerce"
        )


# ============================================================
# 4. GENRE ENCODING
# ============================================================

# Example:
# "Action; Adventure; RPG"
# becomes separate genre variables.

def split_genres(value):

    if pd.isna(value):
        return []

    return [
        genre.strip()
        for genre in str(value).split(";")
        if genre.strip()
    ]


genre_lists = df["primary_genres"].apply(split_genres)

mlb = MultiLabelBinarizer()

genre_encoded = mlb.fit_transform(genre_lists)

genre_columns = [
    "genre_" + genre
    for genre in mlb.classes_
]

genre_df = pd.DataFrame(
    genre_encoded,
    columns=genre_columns,
    index=df.index
)


# ============================================================
# 5. COMBINE ALL FEATURES
# ============================================================

X = pd.concat(
    [
        X_base,
        genre_df
    ],
    axis=1
)

print("\nNumber of total features:", X.shape[1])

print("\nBase features:")
print(base_features)

print("\nGenre features:")
print(genre_columns)


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42

)

print("\nTraining games:", len(X_train))
print("Testing games:", len(X_test))


# ============================================================
# 7. BASELINE
# ============================================================

# Baseline:
# predict the TRAINING MEDIAN for every game.

baseline_value = y_train.median()

baseline_predictions = np.repeat(
    baseline_value,
    len(y_test)
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

print("\n" + "=" * 60)
print("BASELINE")
print("=" * 60)

print(
    "Training-set median:",
    round(baseline_value, 4)
)

print(
    "Baseline Test MAE:",
    round(baseline_mae, 4)
)


# ============================================================
# 8. RIDGE REGRESSION
# ============================================================

alphas = [

    0.01,
    0.1,
    1,
    10,
    100,
    1000,
    10000

]

cv = KFold(

    n_splits=5,

    shuffle=True,

    random_state=42

)

model = Pipeline([

    (
        "imputer",

        SimpleImputer(
            strategy="median"
        )
    ),

    (
        "scaler",

        StandardScaler()
    ),

    (
        "ridge",

        RidgeCV(

            alphas=alphas,

            cv=cv,

            scoring="neg_mean_absolute_error"

        )
    )

])


# ============================================================
# 9. TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# 10. TEST MODEL
# ============================================================

predictions = model.predict(X_test)

ridge_mae = mean_absolute_error(

    y_test,

    predictions

)

best_alpha = model.named_steps["ridge"].alpha_

print("\n" + "=" * 60)
print("RIDGE REGRESSION")
print("=" * 60)

print(
    "Best alpha:",
    best_alpha
)

print(
    "Ridge Test MAE:",
    round(ridge_mae, 4)
)


# ============================================================
# 11. COMPARE WITH BASELINE
# ============================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    "Baseline MAE:",
    round(baseline_mae, 4)
)

print(
    "Ridge MAE:",
    round(ridge_mae, 4)
)

if ridge_mae < baseline_mae:

    improvement = (

        (
            baseline_mae
            - ridge_mae
        )

        / baseline_mae

        * 100

    )

    print(
        "Ridge beats the baseline by",
        round(improvement, 2),
        "%"
    )

else:

    difference = (

        (
            ridge_mae
            - baseline_mae
        )

        / baseline_mae

        * 100

    )

    print(
        "Ridge does NOT beat the baseline."
    )

    print(
        "Ridge MAE is",
        round(difference, 2),
        "% higher than the baseline."
    )


# ============================================================
# 12. COEFFICIENTS
# ============================================================

coefficients = model.named_steps["ridge"].coef_

coef_table = pd.DataFrame({

    "Feature": X.columns,

    "Coefficient": coefficients

})

coef_table["Absolute_Coefficient"] = (

    coef_table["Coefficient"].abs()

)

coef_table = coef_table.sort_values(

    "Absolute_Coefficient",

    ascending=False

)

print("\n" + "=" * 60)
print("TOP 15 FEATURE COEFFICIENTS")
print("=" * 60)

print(

    coef_table[

        [
            "Feature",
            "Coefficient"
        ]

    ]

    .head(15)

    .to_string(index=False)

)


# ============================================================
# 13. SAVE PREDICTIONS
# ============================================================

results = pd.DataFrame({

    "Actual_M6_M1":
        y_test.values,

    "Predicted_M6_M1":
        predictions

})

results["Absolute_Error"] = (

    results["Actual_M6_M1"]
    - results["Predicted_M6_M1"]

).abs()

results.to_csv(

    "result/ridge_predictions_final.csv",

    index=False

)


# ============================================================
# 14. SAVE COEFFICIENTS
# ============================================================

coef_table.to_csv(

    "result/ridge_coefficients_final.csv",

    index=False

)


# ============================================================
# 15. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame({

    "Method": [

        "Baseline",

        "Ridge Regression"

    ],

    "Test_MAE": [

        baseline_mae,

        ridge_mae

    ]

})

summary.to_csv(

    "result/ridge_summary_final.csv",

    index=False

)


# ============================================================
# 16. MAE COMPARISON GRAPH
# ============================================================

plt.figure(
    figsize=(7, 5)
)

plt.bar(

    summary["Method"],

    summary["Test_MAE"]

)

plt.ylabel(
    "Test MAE"
)

plt.title(
    "Baseline vs Regularized Linear Regression"
)

plt.tight_layout()

plt.savefig(

    "result/ridge_mae_comparison_final.png",

    dpi=300

)

plt.show()


# ============================================================
# 17. ACTUAL VS PREDICTED GRAPH
# ============================================================

# Because M6/M1 has extreme values,
# show the central 99% of the test data.

display_max = y_test.quantile(0.99)

plt.figure(
    figsize=(6, 6)
)

plt.scatter(

    y_test,

    predictions,

    alpha=0.4

)

plt.plot(

    [
        0,
        display_max
    ],

    [
        0,
        display_max
    ],

    linestyle="--"

)

plt.xlim(
    0,
    display_max
)

plt.ylim(
    0,
    display_max
)

plt.xlabel(
    "Actual M6/M1 Player Activity Ratio"
)

plt.ylabel(
    "Predicted M6/M1 Player Activity Ratio"
)

plt.title(
    "Ridge Regression: Actual vs Predicted"
)

plt.tight_layout()

plt.savefig(

    "result/ridge_actual_vs_predicted_final.png",

    dpi=300

)

plt.show()


# ============================================================
# 18. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print(
    "Baseline Test MAE:",
    round(baseline_mae, 4)
)

print(
    "Ridge Test MAE:",
    round(ridge_mae, 4)
)

print(
    "Best alpha:",
    best_alpha
)

print(
    "\nFiles created:"
)

print(
    "result/ridge_summary_final.csv"
)

print(
    "result/ridge_predictions_final.csv"
)

print(
    "result/ridge_coefficients_final.csv"
)

print(
    "result/ridge_mae_comparison_final.png"
)

print(
    "result/ridge_actual_vs_predicted_final.png"
)# ============================================================
# 19. ROBUSTNESS CHECKS
# ============================================================

print("\n" + "=" * 60)
print("ROBUSTNESS CHECKS")
print("=" * 60)


# ------------------------------------------------------------
# A. WITHOUT EARLY DECLINE
# ------------------------------------------------------------

features_no_decline = [
    col for col in X.columns
    if col != "M1_M2_decline"
]

X_no_decline = X[features_no_decline]

X_train_nd, X_test_nd, y_train_nd, y_test_nd = train_test_split(
    X_no_decline,
    y,
    test_size=0.20,
    random_state=42
)

baseline_nd = y_train_nd.median()

baseline_pred_nd = np.repeat(
    baseline_nd,
    len(y_test_nd)
)

baseline_mae_nd = mean_absolute_error(
    y_test_nd,
    baseline_pred_nd
)

model_nd = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "ridge",
        RidgeCV(
            alphas=[
                0.01,
                0.1,
                1,
                10,
                100,
                1000,
                10000
            ],
            cv=KFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            ),
            scoring="neg_mean_absolute_error"
        )
    )
])

model_nd.fit(
    X_train_nd,
    y_train_nd
)

pred_nd = model_nd.predict(
    X_test_nd
)

ridge_mae_nd = mean_absolute_error(
    y_test_nd,
    pred_nd
)

print("\nWITHOUT EARLY DECLINE")
print("Baseline MAE:", round(baseline_mae_nd, 4))
print("Ridge MAE:", round(ridge_mae_nd, 4))


# ------------------------------------------------------------
# B. REMOVE EXTREME M6/M1 VALUES
# ------------------------------------------------------------

df_no_extreme = df[
    df["M6_retention"] <= 2
].copy()

print(
    "\nGames remaining after removing M6/M1 > 2:",
    len(df_no_extreme)
)

# Rebuild base features

X_base_extreme = df_no_extreme[
    base_features
].copy()

for col in X_base_extreme.columns:

    if X_base_extreme[col].dtype == "bool":
        X_base_extreme[col] = (
            X_base_extreme[col].astype(int)
        )

    elif X_base_extreme[col].dtype == "object":

        X_base_extreme[col] = (
            X_base_extreme[col]
            .replace({
                "True": 1,
                "False": 0,
                "TRUE": 1,
                "FALSE": 0,
                "true": 1,
                "false": 0
            })
        )

        X_base_extreme[col] = pd.to_numeric(
            X_base_extreme[col],
            errors="coerce"
        )


# Genre encoding again

genre_lists_extreme = (
    df_no_extreme["primary_genres"]
    .apply(split_genres)
)

mlb_extreme = MultiLabelBinarizer()

genre_encoded_extreme = (
    mlb_extreme.fit_transform(
        genre_lists_extreme
    )
)

genre_columns_extreme = [
    "genre_" + genre
    for genre in mlb_extreme.classes_
]

genre_df_extreme = pd.DataFrame(
    genre_encoded_extreme,
    columns=genre_columns_extreme,
    index=df_no_extreme.index
)

X_extreme = pd.concat(
    [
        X_base_extreme,
        genre_df_extreme
    ],
    axis=1
)

y_extreme = (
    df_no_extreme["M6_retention"]
    .astype(float)
)

X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
    X_extreme,
    y_extreme,
    test_size=0.20,
    random_state=42
)

baseline_e = y_train_e.median()

baseline_pred_e = np.repeat(
    baseline_e,
    len(y_test_e)
)

baseline_mae_e = mean_absolute_error(
    y_test_e,
    baseline_pred_e
)

model_e = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "ridge",
        RidgeCV(
            alphas=[
                0.01,
                0.1,
                1,
                10,
                100,
                1000,
                10000
            ],
            cv=KFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            ),
            scoring="neg_mean_absolute_error"
        )
    )
])

model_e.fit(
    X_train_e,
    y_train_e
)

pred_e = model_e.predict(
    X_test_e
)

ridge_mae_e = mean_absolute_error(
    y_test_e,
    pred_e
)

print("\nWITHOUT EXTREME VALUES (M6/M1 <= 2)")
print("Baseline MAE:", round(baseline_mae_e, 4))
print("Ridge MAE:", round(ridge_mae_e, 4))


# ------------------------------------------------------------
# C. SAVE ROBUSTNESS SUMMARY
# ------------------------------------------------------------

robustness_summary = pd.DataFrame({

    "Analysis": [
        "Full Sample",
        "Without Early Decline",
        "M6/M1 <= 2"
    ],

    "Baseline_MAE": [
        baseline_mae,
        baseline_mae_nd,
        baseline_mae_e
    ],

    "Ridge_MAE": [
        ridge_mae,
        ridge_mae_nd,
        ridge_mae_e
    ]

})

robustness_summary.to_csv(
    "result/ridge_robustness_summary.csv",
    index=False
)

print("\nROBUSTNESS SUMMARY")

print(
    robustness_summary.to_string(
        index=False
    )
)

print(
    "\nSaved: ridge_robustness_summary.csv"
)