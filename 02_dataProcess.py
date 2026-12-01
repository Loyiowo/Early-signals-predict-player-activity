import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

DATA_PATH = 'data/final_analysis_dataset.xlsx'
df = pd.read_excel(DATA_PATH)
df = df.dropna(subset=['M6_retention']).copy()
df = df[np.isfinite(df['M6_retention'])]
os.makedirs('data', exist_ok=True)

print(f"📊 参与分析的样本总量: {len(df)} 款游戏\n")


# 统一统计对比函数
def analyze_binary(group_col, label_true, label_false):
  t_data = df[df[group_col] == True]['M6_retention'].dropna()
  f_data = df[df[group_col] == False]['M6_retention'].dropna()
  _, p_val = stats.mannwhitneyu(t_data, f_data, alternative='two-sided')
  res = {
      label_true: {
          'Count': len(t_data),
          'Median': t_data.median(),
          'Mean': t_data.mean(),
      },
      label_false: {
          'Count': len(f_data),
          'Median': f_data.median(),
          'Mean': f_data.mean(),
      },
      'Difference (Median)': t_data.median() - f_data.median(),
      'p-value (Mann-Whitney)': p_val,
      'Significant (p<0.05)': '✅ 是' if p_val < 0.05 else '否',
  }
  return res


# =====================================================================
# 1. Free vs Paid → M6 Retention
# =====================================================================
print('=' * 70)
print('【分析 1】Free vs Paid')
print('=' * 70)
res1 = analyze_binary('is_free', 'Free-to-Play', 'Paid')
for k, v in res1.items():
  print(f'{k}: {v}')

# 图 1：箱线图
df1 = df.copy()
df1['Type'] = df1['is_free'].map({True: 'Free-to-Play', False: 'Paid'})
order1 = ['Paid', 'Free-to-Play']

fig, ax = plt.subplots(figsize=(6, 5.5), dpi=300)
sns.boxplot(
    data=df1,
    x='Type',
    y='M6_retention',
    order=order1,
    hue='Type',
    legend=False,
    palette=['#4C72B0', '#55A868'],
    width=0.4,
    showfliers=False,
    ax=ax,
)

for i, category in enumerate(order1):
  sub_val = df1[df1['Type'] == category]['M6_retention']
  med = sub_val.median()
  cnt = len(sub_val)
  ax.text(
      i,
      med + 0.03,
      f'Median: {med:.3f}',
      ha='center',
      fontweight='bold',
      fontsize=10,
      bbox=dict(
          boxstyle='round,pad=0.25',
          facecolor='white',
          edgecolor='gray',
          alpha=0.9,
      ),
  )
  ax.text(i, -0.07, f'N = {cnt}', ha='center', fontsize=9.5, color='#333333')

ax.axhline(0.50, color='gray', linestyle=':', alpha=0.7, label='Baseline (0.50)')
ax.set_ylim(-0.12, 1.85)
ax.set_title(
    f"1. Paid vs Free (p = {res1['p-value (Mann-Whitney)']:.4f})",
    fontweight='bold',
    pad=12,
)
ax.set_xlabel('')
ax.set_ylabel('M6 Retention Rate (M6 / M1 Players)', fontsize=10)
ax.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('result/dim1_free_vs_paid.png', bbox_inches='tight')
plt.show()

# =====================================================================
# 2. Multiplayer vs Single-player → M6 Retention (按方案 B 全覆盖 5001 条)
# =====================================================================
print('\n' + '=' * 70)
print('【分析 2】Multiplayer vs Single-player')
print('=' * 70)

# 非多人即单人，保留全部 5,001 条样本
df['play_mode'] = np.where(
    df['is_multiplayer'] == True, 'Multiplayer', 'Single-player'
)
m_data = df[df['play_mode'] == 'Multiplayer']['M6_retention'].dropna()
s_data = df[df['play_mode'] == 'Single-player']['M6_retention'].dropna()
_, p_val2 = stats.mannwhitneyu(m_data, s_data, alternative='two-sided')

print(
    f"Multiplayer: Count={len(m_data)}, Median={m_data.median():.4f},"
    f' Mean={m_data.mean():.4f}'
)
print(
    f"Single-player: Count={len(s_data)}, Median={s_data.median():.4f},"
    f' Mean={s_data.mean():.4f}'
)
print(
    f'Median Diff: {m_data.median() - s_data.median():.4f} | p-value:'
    f' {p_val2:.4f}'
)

# 图 2：箱线图
order2 = ['Single-player', 'Multiplayer']
fig, ax = plt.subplots(figsize=(6, 5.5), dpi=300)
sns.boxplot(
    data=df,
    x='play_mode',
    y='M6_retention',
    order=order2,
    hue='play_mode',
    legend=False,
    palette=['#4E79A7', '#F28E2B'],
    width=0.4,
    showfliers=False,
    ax=ax,
)

for i, category in enumerate(order2):
  sub_val = df[df['play_mode'] == category]['M6_retention']
  med = sub_val.median()
  cnt = len(sub_val)
  ax.text(
      i,
      med + 0.03,
      f'Median: {med:.3f}',
      ha='center',
      fontweight='bold',
      fontsize=10,
      bbox=dict(
          boxstyle='round,pad=0.25',
          facecolor='white',
          edgecolor='gray',
          alpha=0.9,
      ),
  )
  ax.text(i, -0.07, f'N = {cnt}', ha='center', fontsize=9.5, color='#333333')

ax.axhline(0.50, color='gray', linestyle=':', alpha=0.7, label='Baseline (0.50)')
ax.set_ylim(-0.12, 1.85)
ax.set_title(
    f'2. Single-player vs Multiplayer (p = {p_val2:.4f})',
    fontweight='bold',
    pad=12,
)
ax.set_xlabel('')
ax.set_ylabel('M6 Retention Rate (M6 / M1 Players)', fontsize=10)
ax.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('result/dim2_multiplayer_vs_singleplayer.png', bbox_inches='tight')
plt.show()

# =====================================================================
# 3. Early Access vs Non-Early Access → M6 Retention
# =====================================================================
print('\n' + '=' * 70)
print('【分析 3】Early Access vs Non-Early Access')
print('=' * 70)
res3 = analyze_binary('is_early_access', 'Early Access', 'Direct Launch')
for k, v in res3.items():
  print(f'{k}: {v}')

# 图 3：箱线图
df3 = df.copy()
df3['EA_Status'] = df3['is_early_access'].map(
    {True: 'Early Access', False: 'Direct Launch'}
)
order3 = ['Direct Launch', 'Early Access']

fig, ax = plt.subplots(figsize=(6, 5.5), dpi=300)
sns.boxplot(
    data=df3,
    x='EA_Status',
    y='M6_retention',
    order=order3,
    hue='EA_Status',
    legend=False,
    palette=['#76B7B2', '#E15759'],
    width=0.4,
    showfliers=False,
    ax=ax,
)

for i, category in enumerate(order3):
  sub_val = df3[df3['EA_Status'] == category]['M6_retention']
  med = sub_val.median()
  cnt = len(sub_val)
  ax.text(
      i,
      med + 0.03,
      f'Median: {med:.3f}',
      ha='center',
      fontweight='bold',
      fontsize=10,
      bbox=dict(
          boxstyle='round,pad=0.25',
          facecolor='white',
          edgecolor='gray',
          alpha=0.9,
      ),
  )
  ax.text(i, -0.07, f'N = {cnt}', ha='center', fontsize=9.5, color='#333333')

ax.axhline(0.50, color='gray', linestyle=':', alpha=0.7, label='Baseline (0.50)')
ax.set_ylim(-0.12, 1.85)
ax.set_title(
    f"3. Non-EA vs Early Access (p = {res3['p-value (Mann-Whitney)']:.4f})",
    fontweight='bold',
    pad=12,
)
ax.set_xlabel('')
ax.set_ylabel('M6 Retention Rate (M6 / M1 Players)', fontsize=10)
ax.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('result/dim3_early_access_vs_nonea.png', bbox_inches='tight')
plt.show()

# =====================================================================
# 4. Genre → M6 Retention (过滤非游戏软件 + 0.50 基准线 + 标注样本量 N)
# =====================================================================
print('\n' + '=' * 70)
print('【分析 4】Genre → M6 Retention')
print('=' * 70)

genre_records = []
for _, row in df.iterrows():
  g_str = str(row.get('primary_genres', ''))
  genres = [x.strip() for x in g_str.split(';') if x.strip()]
  for g in genres:
    genre_records.append({'genre': g, 'M6_retention': row['M6_retention']})

df_genre_long = pd.DataFrame(genre_records)

# 过滤软件标签、发售状态与空值
exclude_genres = {
    'Video Production',
    'Animation & Modeling',
    'Utilities',
    'Design & Illustration',
    'Audio Production',
    'Web Publishing',
    'Software Training',
    'Photo Editing',
    'Early Access',
    'Free To Play',
    'nan',
    'None',
}

genre_stats = (
    df_genre_long[~df_genre_long['genre'].isin(exclude_genres)]
    .groupby('genre')['M6_retention']
    .agg(Count='count', Median='median', Mean='mean')
    .query('Count >= 10')
    .sort_values(by='Median', ascending=True)
)
print(genre_stats.sort_values(by='Median', ascending=False).to_string())


import matplotlib.patches as mpatches

# 1. 动态确认并提取整体样本的中位数
overall_median = df['M6_retention'].median()

# 图 4：水平条形图整合（调整版）
fig, ax = plt.subplots(figsize=(9, 6.5), dpi=300)

y_pos = np.arange(len(genre_stats))
medians = genre_stats['Median'].values
counts = genre_stats['Count'].values
genres = genre_stats.index.tolist()

# 高于等于整体中位数用深蓝，低于用橙红
colors = ['#2b5c8f' if m >= overall_median else '#d95f02' for m in medians]

ax.barh(
    y_pos, medians, color=colors, height=0.6, edgecolor='black', linewidth=0.8
)

# 绘制整体中位数基准线
ax.axvline(
    overall_median,
    color='gray',
    linestyle='--',
    linewidth=1.4,
    alpha=0.85,
)

# 条形末端标注（字号 10.5）
for i, (m, c) in enumerate(zip(medians, counts)):
  ax.text(
      m + 0.012,
      i,
      f'{m:.3f} (N={c})',
      va='center',
      fontsize=10.5,
      fontweight='bold',
  )

# 坐标轴刻度与标签
ax.set_yticks(y_pos)
ax.set_yticklabels(genres, fontsize=11.5)
ax.tick_params(axis='x', labelsize=10.5)

# 给右侧留足空间，防止文字顶到图表边缘
ax.set_xlim(0, 0.88)
ax.set_xlabel('Median M6 Retention Rate (M6 / M1 Players)', fontsize=12)

# 标题
ax.set_title(
    'Median M6 Retention by Genre (N ≥ 10)',
    fontsize=13.5,
    fontweight='bold',
    pad=38,  # 加大顶部间距给横向图例腾出空间
)

# 构造图例元素
legend_handles = [
    mpatches.Patch(color='#2b5c8f', label=f'≥ {overall_median:.2f}'),
    mpatches.Patch(color='#d95f02', label=f'< {overall_median:.2f}'),
    plt.Line2D(
        [0],
        [0],
        color='gray',
        linestyle='--',
        linewidth=1.4,
        label=f'Overall Sample Median ({overall_median:.2f})',
    ),
]

# 图例移至顶部正中央横向排列，彻底解决遮挡问题
ax.legend(
    handles=legend_handles,
    loc='lower center',
    bbox_to_anchor=(0.5, 1.01),
    ncol=3,
    frameon=True,
    framealpha=0.9,
    fontsize=10,
)

# 图表下方增加重叠说明注释
fig.text(
    0.05,
    -0.05,
    "* Genres may overlap; a game can be counted in more than one genre."
    " \n** Excludes non-game applications (e.g.,"
    " Utilities, Animation & Modeling) and non-genre store tags (Early Access,"
    " Free to Play).",
    ha="left",
    fontsize=9.5,
    style="italic",
    color="#444444",
)

plt.tight_layout()
plt.savefig('result/dim4_genre_retention.png', dpi=300, bbox_inches='tight')
plt.show()

# =====================================================================
# 5. 导出全英文 EDA 统计汇总结果到 result/eda_static_features_summary.xlsx
# =====================================================================
os.makedirs('result', exist_ok=True)
eda_excel_path = os.path.join('result', 'eda_static_features_summary.xlsx')

# Sheet 1：前 3 个二分类特征的完整统计对比（N、中位数、均值、中位数差、p值、显著性）
binary_summary_rows = [
    {
        'Dimension': '1. Pricing Model',
        'Group A': 'Free-to-Play',
        'N (Group A)': res1['Free-to-Play']['Count'],
        'Median (Group A)': round(res1['Free-to-Play']['Median'], 4),
        'Mean (Group A)': round(res1['Free-to-Play']['Mean'], 4),
        'Group B': 'Paid',
        'N (Group B)': res1['Paid']['Count'],
        'Median (Group B)': round(res1['Paid']['Median'], 4),
        'Mean (Group B)': round(res1['Paid']['Mean'], 4),
        'Median Diff (A - B)': round(res1['Difference (Median)'], 4),
        'Mann-Whitney p-value': round(res1['p-value (Mann-Whitney)'], 4),
        'Significant (p < 0.05)': (
            'Yes' if res1['p-value (Mann-Whitney)'] < 0.05 else 'No'
        ),
    },
    {
        'Dimension': '2. Play Mode',
        'Group A': 'Multiplayer',
        'N (Group A)': len(m_data),
        'Median (Group A)': round(m_data.median(), 4),
        'Mean (Group A)': round(m_data.mean(), 4),
        'Group B': 'Single-player',
        'N (Group B)': len(s_data),
        'Median (Group B)': round(s_data.median(), 4),
        'Mean (Group B)': round(s_data.mean(), 4),
        'Median Diff (A - B)': round(m_data.median() - s_data.median(), 4),
        'Mann-Whitney p-value': round(p_val2, 4),
        'Significant (p < 0.05)': 'Yes' if p_val2 < 0.05 else 'No',
    },
    {
        'Dimension': '3. Release Strategy',
        'Group A': 'Early Access',
        'N (Group A)': res3['Early Access']['Count'],
        'Median (Group A)': round(res3['Early Access']['Median'], 4),
        'Mean (Group A)': round(res3['Early Access']['Mean'], 4),
        'Group B': 'Direct Launch',
        'N (Group B)': res3['Direct Launch']['Count'],
        'Median (Group B)': round(res3['Direct Launch']['Median'], 4),
        'Mean (Group B)': round(res3['Direct Launch']['Mean'], 4),
        'Median Diff (A - B)': round(res3['Difference (Median)'], 4),
        'Mann-Whitney p-value': round(res3['p-value (Mann-Whitney)'], 4),
        'Significant (p < 0.05)': (
            'Yes' if res3['p-value (Mann-Whitney)'] < 0.05 else 'No'
        ),
    },
]
df_binary_summary = pd.DataFrame(binary_summary_rows)

# Sheet 2：各游戏品类（Genre）的留存率排名与基准线对比
df_genre_summary = (
    genre_stats.sort_values(by='Median', ascending=False)
    .reset_index()
    .rename(
        columns={
            'genre': 'Genre',
            'Count': 'Game Count (N)',
            'Median': 'Median M6 Retention',
            'Mean': 'Mean M6 Retention',
        }
    )
)
df_genre_summary['Overall Sample Median'] = round(overall_median, 4)
df_genre_summary['Diff vs Overall Median'] = (
    df_genre_summary['Median M6 Retention'] - overall_median
).round(4)
df_genre_summary['Median M6 Retention'] = df_genre_summary[
    'Median M6 Retention'
].round(4)
df_genre_summary['Mean M6 Retention'] = df_genre_summary[
    'Mean M6 Retention'
].round(4)

with pd.ExcelWriter(eda_excel_path, engine='openpyxl') as writer:
  df_binary_summary.to_excel(
      writer, sheet_name='Binary_Features_Comparison', index=False
  )
  df_genre_summary.to_excel(
      writer, sheet_name='Genre_Retention_Ranking', index=False
  )

print(f'\n✔ EDA summary Excel exported to: {eda_excel_path}')