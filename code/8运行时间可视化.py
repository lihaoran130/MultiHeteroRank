# -*- coding: utf-8 -*-
"""
================================================================================
多层中心性指标运行时间分析 —— Information Sciences 期刊格式
================================================================================
在 timing_64combos_multi_omega_detail.csv 的基础上, 只保留 5 个多层指标,
将 64 种异质性组合压缩为 8 类异质性, 并生成:
    Table  : 8 类异质性 × 5 多层指标 × 5 个 ω  (均值 ± 标准差, ms)
    Figure : Scalability —— 运行时间随网络总节点数 N 的幂律标度 (log-log + 拟合)
只输出 一表一图 (期刊推荐的最精炼表述形式).
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════════
# 期刊排版: Times New Roman, serif, 600 dpi, PDF 可编辑
# ════════════════════════════════════════════════════════════════════
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Times'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'axes.linewidth': 0.8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'legend.frameon': False,
    'figure.dpi': 120,
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'mathtext.fontset': 'stix',
})

# ════════════════════════════════════════════════════════════════════
# 多层指标 (5 个) 及显示映射 —— 与用户代码的 metric_names 对齐
# ════════════════════════════════════════════════════════════════════
MULTILAYER_METRICS = [
    'multilayer_domirank',      # → MultiHeteroRank (用户重命名)
    'MultilayerPageRank',
    'MultilayerEigenvector',
    'MultilayerBetweenness',
    'CoupledPageRank',
]

METRIC_DISPLAY = {
    'multilayer_domirank':   'MultiHeteroRank',
    'MultilayerPageRank':    'ML-PageRank',
    'MultilayerEigenvector': 'ML-Eigen',
    'MultilayerBetweenness': 'ML-Between',
    'CoupledPageRank':       'CoupledPR',
}

# 每个指标一个专门的颜色 + marker (与用户的 metric_colors 一致)
METRIC_COLOR = {
    'MultiHeteroRank': '#e41a1c',   # 红
    'ML-PageRank':     '#66c2a5',   # 青绿
    'ML-Eigen':        '#fc8d62',   # 珊瑚
    'ML-Between':      '#8da0cb',   # 淡蓝紫
    'CoupledPR':       '#e78ac3',   # 玫红
}
METRIC_MARKER = {
    'MultiHeteroRank': 'o',
    'ML-PageRank':     's',
    'ML-Eigen':        '^',
    'ML-Between':      'D',
    'CoupledPR':       'v',
}

# 8 类异质性顺序 + 显示
CATEGORY_ORDER = [
    'Homogeneous',
    'Single_Node', 'Single_Weight', 'Single_Degree',
    'Double_Node_Weight', 'Double_Node_Degree', 'Double_Weight_Degree',
    'Triple_All',
]
CATEGORY_DISPLAY = {
    'Homogeneous':          r'H$_0$: Homogeneous',
    'Single_Node':          r'H$_1^N$: Node',
    'Single_Weight':        r'H$_1^W$: Weight',
    'Single_Degree':        r'H$_1^D$: Degree',
    'Double_Node_Weight':   r'H$_2^{NW}$: N+W',
    'Double_Node_Degree':   r'H$_2^{ND}$: N+D',
    'Double_Weight_Degree': r'H$_2^{WD}$: W+D',
    'Triple_All':           r'H$_3$: N+W+D',
}
CATEGORY_PLAIN = {  # 表格里不用 LaTeX 数学符号
    'Homogeneous':          'H0: Homogeneous',
    'Single_Node':          'H1a: Node',
    'Single_Weight':        'H1b: Weight',
    'Single_Degree':        'H1c: Degree',
    'Double_Node_Weight':   'H2a: N+W',
    'Double_Node_Degree':   'H2b: N+D',
    'Double_Weight_Degree': 'H2c: W+D',
    'Triple_All':           'H3: N+W+D',
}


# ════════════════════════════════════════════════════════════════════
# 1. 数据预处理
# ════════════════════════════════════════════════════════════════════
def load_and_filter(csv_path: str) -> pd.DataFrame:
    """读取详细结果, 只保留 5 个多层指标, 并加上显示列。"""
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df = df[df['metric'].isin(MULTILAYER_METRICS)].copy()
    df['metric_display'] = df['metric'].map(METRIC_DISPLAY)
    df['time_ms'] = df['mean_time'] * 1000.0
    print(f'Loaded {len(df):,} records for {df["metric_display"].nunique()} '
          f'multilayer metrics across {df["combo_name"].nunique()} configurations '
          f'and {df["omega"].nunique()} ω values.')
    return df


# ════════════════════════════════════════════════════════════════════
# 2. 表 —— 8 类异质性 × 5 多层指标 × 5 个 ω (ms, mean ± std)
# ════════════════════════════════════════════════════════════════════
def build_table(df: pd.DataFrame, out_dir: str):
    """
    生成 Information Sciences 风格的表格。
    行 : 8 类异质性
    列 : (ω, metric) 的双层列索引
    值 : mean ± std (ms), 基于该类别下所有组合 × 重复的平均
    """
    grp = df.groupby(['category', 'omega', 'metric_display'])['time_ms']
    mean = grp.mean().unstack(['omega', 'metric_display'])
    std  = grp.std().unstack(['omega', 'metric_display'])

    # 按类别顺序 + 指标顺序排
    metric_order = [METRIC_DISPLAY[m] for m in MULTILAYER_METRICS]
    omegas = sorted(df['omega'].unique())
    col_tuples = [(w, m) for w in omegas for m in metric_order]
    mean = mean.reindex(index=CATEGORY_ORDER, columns=pd.MultiIndex.from_tuples(col_tuples))
    std  = std.reindex(index=CATEGORY_ORDER, columns=pd.MultiIndex.from_tuples(col_tuples))

    # 2a) 完整表 (mean ± std)
    display_rows = []
    for cat in CATEGORY_ORDER:
        row = {'Heterogeneity': CATEGORY_PLAIN[cat]}
        for w in omegas:
            for m in metric_order:
                mu = mean.loc[cat, (w, m)]
                sd = std.loc[cat, (w, m)]
                row[f'ω={w} | {m}'] = f'{mu:.2f} ± {sd:.2f}' if pd.notna(mu) else '—'
        display_rows.append(row)
    tbl_full = pd.DataFrame(display_rows)
    tbl_full.to_csv(os.path.join(out_dir, 'Table_multilayer_runtime_full.csv'),
                    index=False, encoding='utf-8-sig')

    # 2b) 紧凑表 (只要均值; 为期刊主表推荐)
    comp_rows = []
    for cat in CATEGORY_ORDER:
        row = {'Heterogeneity': CATEGORY_PLAIN[cat]}
        for m in metric_order:
            # 在每个 ω 下分别给均值 (5 个)
            for w in omegas:
                row[f'{m} (ω={w})'] = f'{mean.loc[cat, (w, m)]:.2f}'
        comp_rows.append(row)
    tbl_compact = pd.DataFrame(comp_rows)
    tbl_compact.to_csv(os.path.join(out_dir, 'Table_multilayer_runtime_compact.csv'),
                       index=False, encoding='utf-8-sig')

    # 2c) LaTeX booktabs —— 分指标分组, 期刊主表形式
    # 列结构: Heterogeneity | ω=0.2 | ω=0.4 | ω=0.6 | ω=0.8 | ω=1.0 | avg
    # 每个指标一行组
    lines = []
    lines.append(r'\begin{table*}[!t]')
    lines.append(r'\centering')
    lines.append(
        r'\caption{Average running time (ms, mean $\pm$ std over 100 replicates) '
        r'of the five multilayer centrality metrics on eight heterogeneity '
        r'categories and five inter-layer coupling strengths $\omega$. '
        r'H$_0$ is the homogeneous baseline; H$_1^{N/W/D}$, H$_2^{\cdot}$ and '
        r'H$_3$ correspond to single-, double- and triple-source heterogeneity.}')
    lines.append(r'\label{tab:multilayer_runtime}')
    lines.append(r'\footnotesize')
    lines.append(r'\setlength{\tabcolsep}{3.5pt}')
    lines.append(r'\renewcommand{\arraystretch}{1.15}')
    lines.append(r'\begin{tabular}{l l ' + 'r ' * len(omegas) + 'r}')
    lines.append(r'\toprule')
    header2 = ['Metric', 'Heterogeneity'] + [rf'$\omega={w}$' for w in omegas] + ['Avg.']
    lines.append(' & '.join(header2) + r' \\')
    lines.append(r'\midrule')

    for i, m in enumerate(metric_order):
        # 每个指标一组, 8 行
        for j, cat in enumerate(CATEGORY_ORDER):
            vals = [mean.loc[cat, (w, m)] for w in omegas]
            stds = [std.loc[cat, (w, m)] for w in omegas]
            row_mean = np.nanmean(vals)
            entries = [
                f'{mu:.2f}$\\pm${sd:.2f}' if pd.notna(mu) else '—'
                for mu, sd in zip(vals, stds)
            ]
            metric_cell = rf'\multirow{{8}}{{*}}{{{m}}}' if j == 0 else ''
            lines.append(
                f'{metric_cell} & {CATEGORY_PLAIN[cat]} & '
                + ' & '.join(entries) + f' & {row_mean:.2f} \\\\')
        if i < len(metric_order) - 1:
            lines.append(r'\midrule')

    lines.append(r'\bottomrule')
    lines.append(r'\end{tabular}')
    lines.append(r'\end{table*}')

    tex_path = os.path.join(out_dir, 'Table_multilayer_runtime.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f'[Table]   CSV (full)    : {out_dir}/Table_multilayer_runtime_full.csv')
    print(f'[Table]   CSV (compact) : {out_dir}/Table_multilayer_runtime_compact.csv')
    print(f'[Table]   LaTeX         : {tex_path}')
    return mean


# ════════════════════════════════════════════════════════════════════
# 3. 图 —— Scalability (log-log, 幂律拟合)
# ════════════════════════════════════════════════════════════════════
def build_scalability_figure(df: pd.DataFrame, out_dir: str):
    """
    真正的 scalability 图:
      - 横轴 : 总节点数 N (log)
      - 纵轴 : 运行时间 ms (log)
      - 5 条不同颜色的数据云 + 线性拟合线
      - 每个指标给出经验幂律 t ∝ N^β 及 R²
      - 单 panel (期刊主图样式)
    """
    metric_order = [METRIC_DISPLAY[m] for m in MULTILAYER_METRICS]

    # 把同一 (combo, rep, total_nodes) 下的所有 ω 取均值,
    # 这样一个点表示"在一个网络上"该指标的平均运行时间,
    # 保证散点和拟合直接反映 N 的影响。
    agg = df.groupby(['combo_name', 'rep', 'total_nodes', 'metric_display'])['time_ms'].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6.5, 4.4))

    fit_rows = []
    for m in metric_order:
        sub = agg[agg['metric_display'] == m]
        x = sub['total_nodes'].values.astype(float)
        y = sub['time_ms'].values.astype(float)
        mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]

        c = METRIC_COLOR[m]
        mk = METRIC_MARKER[m]
        ax.scatter(x, y, s=10, alpha=0.22, color=c, edgecolor='none', zorder=2)

        if len(x) > 5:
            lx, ly = np.log(x), np.log(y)
            slope, intercept, r, _, se = stats.linregress(lx, ly)
            # 置信区间 (slope ± 1.96·se)
            xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 80)
            yy = np.exp(intercept) * xx ** slope
            ax.plot(xx, yy, '-', color=c, linewidth=1.9, zorder=4,
                    label=rf'{m}: $\beta={slope:.2f}$, $R^2={r**2:.2f}$')
            # 再加一个 marker 放在拟合线中点, 便于图例对应
            mid = len(xx) // 2
            ax.scatter(xx[mid], yy[mid], marker=mk, s=55, color=c,
                       edgecolor='black', linewidth=0.6, zorder=5)

            fit_rows.append({
                'metric': m,
                'slope_beta': slope,
                'intercept_log_a': intercept,
                'a_coef': np.exp(intercept),
                'R2': r ** 2,
                'se_beta': se,
                'n_points': len(x),
            })

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'Total number of nodes $N$')
    ax.set_ylabel('Running time (ms)')
    ax.grid(True, which='both', linestyle=':', alpha=0.45)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', fontsize=8.3, ncol=1,
              title=r'$t \;\propto\; N^{\beta}$', title_fontsize=9,
              labelspacing=0.35)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'Figure_scalability.{ext}'))
    plt.close(fig)

    # 把拟合参数也存一份, 便于正文引用
    fit_df = pd.DataFrame(fit_rows).sort_values('slope_beta')
    fit_df.to_csv(os.path.join(out_dir, 'Figure_scalability_fit.csv'),
                  index=False, encoding='utf-8-sig')

    print(f'[Figure]  PDF/PNG       : {out_dir}/Figure_scalability.(pdf|png)')
    print(f'[Figure]  Fit params    : {out_dir}/Figure_scalability_fit.csv')
    print('\nEmpirical scaling exponents  t ∝ N^β :')
    print(fit_df[['metric', 'slope_beta', 'R2']].to_string(index=False))
    return fit_df


# ════════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════════
def main(csv_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print('=' * 72)
    print('多层中心性指标 —— 运行时间表 + Scalability 图')
    print('=' * 72)
    print(f'Input : {csv_path}')
    print(f'Output: {out_dir}\n')

    df = load_and_filter(csv_path)
    build_table(df, out_dir)
    build_scalability_figure(df, out_dir)

    print('\n' + '=' * 72)
    print('Done.')
    print('=' * 72)


if __name__ == '__main__':
    INPUT_CSV  = r'E:/traderank/钴产业链/结果3/timing_64combos_multi_omega_detail.csv'
    OUTPUT_DIR = r'E:/traderank/钴产业链/结果3/multilayer_summary/'
    main(INPUT_CSV, OUTPUT_DIR)