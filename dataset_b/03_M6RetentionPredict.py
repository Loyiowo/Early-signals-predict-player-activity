from collections import Counter
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 0. 加载数据
# ==============================================================================
filepath = "data/final_analysis_dataset.xlsx"
df = pd.read_excel(filepath, sheet_name="Sheet1")

# ==============================================================================
# 第 1 步：构造预测目标 & 80/20 严格切分（零数据泄露）
# ==============================================================================
df["Y_ratio"] = df["M6_retention"]  # 核心目标 1：原始半年留存率 (M6/M1)
df["Y_log_ratio"] = np.log1p(
    df["M6_retention"]
)  # 核心目标 2：对数半年留存率 log1p(M6/M1)
df["Y_m1"] = np.log1p(df["M1_AvgPlayers"])  # 核心目标 3：首月玩家规模 log1p(M1)
df["Y_m6"] = np.log1p(df["M6_AvgPlayers"])  # 补充目标 4：半年玩家规模 log1p(M6)

train_df, test_df = train_test_split(df, test_size=0.20, random_state=92)
train_df = train_df.copy()
test_df = test_df.copy()

# ==============================================================================
# 第 2 步：特征工程（严格限定在你负责的静态产品属性范围内）
# ==============================================================================
# 2.1 处理多标签 primary_genres（仅在训练集统计频次 N >= 10）
exclude_tags = {
    "Utilities",
    "Video Production",
    "Animation & Modeling",
    "Design & Illustration",
    "Audio Production",
    "Web Publishing",
    "Software Training",
    "Photo Editing",
    "Game Development",
    "Education",
    "Early Access",
    "Free To Play",
    "Free to Play",
    "nan",
    "None",
    "",
}


def parse_genres(series):
  return series.fillna("").apply(
      lambda s: [
          g.strip()
          for g in str(s).split(";")
          if g.strip() and g.strip() not in exclude_tags
      ]
  )


train_genres_list = parse_genres(train_df["primary_genres"])
test_genres_list = parse_genres(test_df["primary_genres"])

genre_counts = Counter(g for genres in train_genres_list for g in genres)
valid_genres = sorted([g for g, cnt in genre_counts.items() if cnt >= 10])

genre_cols = []
for g in valid_genres:
  col_name = f"genre_{g.replace(' ', '_').replace('&', 'and')}"
  train_df[col_name] = train_genres_list.apply(lambda lst: int(g in lst))
  test_df[col_name] = test_genres_list.apply(lambda lst: int(g in lst))
  genre_cols.append(col_name)

# 2.2 处理二分类特征（转为 0/1 整数，若有缺失值填 0）
binary_cols = [
    "is_free",
    "is_early_access",
    "is_singleplayer",
    "is_multiplayer",
    "is_coop",
    "tag_roguelike",
    "tag_sandbox_building",
    "has_workshop",
    "has_full_controller",
]
for col in binary_cols:
  train_df[col] = train_df[col].fillna(0).astype(int)
  test_df[col] = test_df[col].fillna(0).astype(int)

# 2.3 处理数值型与偏态计数特征
# 价格与年份缺失值用训练集的中位数填补（防止泄露）
for num_col in ["initial_price_usd", "release_year", "language_count"]:
  med_val = train_df[num_col].median()
  train_df[num_col] = train_df[num_col].fillna(med_val)
  test_df[num_col] = test_df[num_col].fillna(med_val)

# 抢先体验跨度（正式发售年 - 最早可玩年，最小为 0）
train_df["earliest_playable_year"] = train_df[
    "earliest_playable_year"
].fillna(train_df["release_year"])
test_df["earliest_playable_year"] = test_df["earliest_playable_year"].fillna(
    test_df["release_year"]
)
train_df["ea_span_years"] = (
    train_df["release_year"] - train_df["earliest_playable_year"]
).clip(lower=0)
test_df["ea_span_years"] = (
    test_df["release_year"] - test_df["earliest_playable_year"]
).clip(lower=0)

# 对高度右偏的计数特征做 log1p 变换
train_df["log1p_dlc_count"] = np.log1p(train_df["dlc_count"].fillna(0))
test_df["log1p_dlc_count"] = np.log1p(test_df["dlc_count"].fillna(0))

train_df["log1p_achievement_count"] = np.log1p(
    train_df["achievement_count"].fillna(0)
)
test_df["log1p_achievement_count"] = np.log1p(
    test_df["achievement_count"].fillna(0)
)

# 汇总你负责的全部静态特征列
static_features = (
    genre_cols
    + binary_cols
    + [
        "initial_price_usd",
        "release_year",
        "ea_span_years",
        "language_count",
        "log1p_dlc_count",
        "log1p_achievement_count",
    ]
)

X_train = train_df[static_features]
X_test = test_df[static_features]
print(f"✔ 共构建 {len(static_features)} 个纯静态游戏属性特征。")

# ==============================================================================
# 第 3 & 4 步：模型训练与 5 折交叉验证调优
# ==============================================================================
cv = KFold(n_splits=5, shuffle=True, random_state=42)

tasks = {
    "1. Raw Retention Ratio (M6/M1)": (
        train_df["Y_ratio"],
        test_df["Y_ratio"],
    ),
    "2. Log Retention Ratio log1p(M6/M1)": (
        train_df["Y_log_ratio"],
        test_df["Y_log_ratio"],
    ),
    "3. Launch Scale log1p(M1_AvgPlayers)": (
        train_df["Y_m1"],
        test_df["Y_m1"],
    ),
    "4. 6-Month Scale log1p(M6_AvgPlayers)": (
        train_df["Y_m6"],
        test_df["Y_m6"],
    ),
}

summary_rows = []
fitted_models = {}

print("开始训练静态属性预测模型（L1 损失随机森林 + Ridge + Lasso）...\n")

for task_name, (y_tr, y_te) in tasks.items():
  base_val = y_tr.median()

  # Ridge
  ridge_grid = GridSearchCV(
      Pipeline([("scaler", StandardScaler()), ("model", Ridge(random_state=42))]),
      {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]},
      cv=cv,
      scoring="neg_mean_absolute_error",
      n_jobs=-1,
  ).fit(X_train, y_tr)

  # Lasso
  lasso_grid = GridSearchCV(
      Pipeline([
          ("scaler", StandardScaler()),
          ("model", Lasso(max_iter=10000, random_state=42)),
      ]),
      {"model__alpha": [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
      cv=cv,
      scoring="neg_mean_absolute_error",
      n_jobs=-1,
  ).fit(X_train, y_tr)

  # Random Forest (L1 损失)
  rf_grid = GridSearchCV(
      RandomForestRegressor(criterion="absolute_error", random_state=42),
      {
          "n_estimators": [200],
          "max_depth": [5, 10, 15],
          "min_samples_leaf": [5, 10, 20],
      },
      cv=cv,
      scoring="neg_mean_absolute_error",
      n_jobs=-1,
  ).fit(X_train, y_tr)

  base_mae = mean_absolute_error(y_te, np.full(len(y_te), base_val))
  ridge_mae = mean_absolute_error(y_te, ridge_grid.predict(X_test))
  lasso_mae = mean_absolute_error(y_te, lasso_grid.predict(X_test))
  rf_mae = mean_absolute_error(y_te, rf_grid.predict(X_test))

  best_mae = min(ridge_mae, lasso_mae, rf_mae)
  rel_imp = (base_mae - best_mae) / base_mae * 100

  summary_rows.append({
      "Target / Task": task_name,
      "Baseline Test MAE": round(base_mae, 4),
      "Ridge Test MAE": round(ridge_mae, 4),
      "Lasso Test MAE": round(lasso_mae, 4),
      "Random Forest (L1) Test MAE": round(rf_mae, 4),
      "Beats Baseline": "Yes" if best_mae < base_mae else "No",
      "Relative MAE Reduction (%)": (
          f"{rel_imp:.2f}%" if best_mae < base_mae else f"-{abs(rel_imp):.2f}%"
      ),
  })

  fitted_models[task_name] = {
      "Ridge": ridge_grid.best_estimator_,
      "Lasso": lasso_grid.best_estimator_,
      "RF": rf_grid.best_estimator_,
  }

results_df = pd.DataFrame(summary_rows)
print("=" * 95)
print("【Final Results】Static Game Features Prediction Performance (Test Set)")
print("=" * 95)
print(results_df.to_string(index=False))

# ==============================================================================
# 第 5 步：导出全英文结果到 result/static_features_results.xlsx
# ==============================================================================
os.makedirs("result", exist_ok=True)
output_path = os.path.join("result", "static_features_results.xlsx")


def get_feature_importance_df(task_key):
  m = fitted_models[task_key]
  return pd.DataFrame({
      "Feature": static_features,
      "Ridge Standardized Coef": np.round(
          m["Ridge"].named_steps["model"].coef_, 4
      ),
      "Lasso Standardized Coef": np.round(
          m["Lasso"].named_steps["model"].coef_, 4
      ),
      "RF (L1) Feature Importance": np.round(
          m["RF"].feature_importances_, 4
      ),
  }).sort_values(by="RF (L1) Feature Importance", ascending=False)


with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
  results_df.to_excel(
      writer, sheet_name="Model_Performance_Summary", index=False
  )
  get_feature_importance_df("1. Raw Retention Ratio (M6/M1)").to_excel(
      writer, sheet_name="Features_Raw_Retention", index=False
  )
  get_feature_importance_df("2. Log Retention Ratio log1p(M6/M1)").to_excel(
      writer, sheet_name="Features_Log_Retention", index=False
  )
  get_feature_importance_df("3. Launch Scale log1p(M1_AvgPlayers)").to_excel(
      writer, sheet_name="Features_Launch_Scale_M1", index=False
  )
  get_feature_importance_df("4. 6-Month Scale log1p(M6_AvgPlayers)").to_excel(
      writer, sheet_name="Features_6Month_Scale_M6", index=False
  )

print(f"\n✔ Exported successfully to: {output_path}")