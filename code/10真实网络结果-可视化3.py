"""
针对shi.py输出结果的可视化脚本（12种中心性指标增强版）
✅ 修复标记点显示过少的问题
✅ 符合子刊标准的学术图表风格
✅ 图例位置调整为左下角
✅ 支持12种中心性指标的对比分析（含多层网络指标）
✅ 智能文件匹配，提高对文件命名变化的容错性
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import os
from pathlib import Path
import argparse

# 设置全局字体和样式 - 符合子刊标准
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['xtick.major.width'] = 1.0
plt.rcParams['ytick.major.width'] = 1.0
plt.rcParams['xtick.major.size'] = 3.5
plt.rcParams['ytick.major.size'] = 3.5

# 12种中心性指标配置 - 使用更专业的配色方案（新增4种多层网络指标）
CENTRALITY_CONFIGS = {
    'multilayer_domirank': {'label': 'MultiHeteroRank', 'color': '#d62728', 'marker': 'o', 'linestyle': '-'},
    'degree_centrality': {'label': 'Degree', 'color': '#1f77b4', 'marker': 's', 'linestyle': '-'},
    'weighted_degree_centrality': {'label': 'Weighted Degree', 'color': '#2ca02c', 'marker': '^', 'linestyle': '-'},
    'pagerank': {'label': 'PageRank', 'color': '#9467bd', 'marker': 'D', 'linestyle': '-'},
    'betweenness': {'label': 'Betweenness', 'color': '#ff7f0e', 'marker': 'v', 'linestyle': '-'},
    'closeness': {'label': 'Closeness', 'color': '#8c564b', 'marker': '<', 'linestyle': '-'},
    'eigenvector_centrality': {'label': 'Eigenvector', 'color': '#e377c2', 'marker': '>', 'linestyle': '-'},
    'collective_influence': {'label': 'CI', 'color': '#7f7f7f', 'marker': 'p', 'linestyle': '-'},
    # 新增的多层网络中心性指标
    'MultilayerPageRank': {'label': 'ML-PageRank', 'color': '#17becf', 'marker': 'h', 'linestyle': '-'},
    'MultilayerEigenvector': {'label': 'ML-Eigenvector', 'color': '#bcbd22', 'marker': '*', 'linestyle': '-'},
    # 'MultilayerBetweenness': {'label': 'Multilayer BC', 'color': '#f7b6d3', 'marker': 'X', 'linestyle': '-'},
    'CoupledPageRank': {'label': 'Coupled PageRank', 'color': '#2f4f4f', 'marker': '+', 'linestyle': '-'}
}


def read_values(file_path):
    """读取txt文件中的数值"""
    try:
        with open(file_path, 'r') as f:
            return [float(line.strip()) for line in f if line.strip()]
    except Exception as e:
        print(f"读取文件失败 {file_path}: {e}")
        return []


class ShiResultVisualizer:
    """shi.py结果可视化类"""

    def __init__(self, data_dir, output_dir='./shi_visualization_output', debug=False):
        """
        初始化

        参数:
            data_dir: shi.py的输出目录（包含StepRatio_0.0000等子目录）
            output_dir: 可视化输出目录
            debug: 是否显示详细调试信息
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.debug = debug

        print(f"数据目录: {self.data_dir}")
        print(f"输出目录: {self.output_dir}")

        # 检测可用的网络和层组合
        self.available_data = self._detect_available_data()
        print(f"\n检测到 {len(self.available_data)} 组数据:")
        for data in self.available_data:
            print(f"  - {data['network']}, 层组合: {data['layers']}")

    def _detect_available_data(self):
        """自动检测可用的数据"""
        available = []

        # 查找StepRatio子目录
        step_dirs = list(self.data_dir.glob("StepRatio_*"))

        if self.debug:
            print(f"\n检测到 {len(step_dirs)} 个StepRatio目录:")
            for step_dir in step_dirs:
                print(f"  - {step_dir}")

        for step_dir in step_dirs:
            # 查找Cost文件
            cost_files = list(step_dir.glob("Cost_*.txt"))

            if self.debug:
                print(f"\n在 {step_dir.name} 中找到 {len(cost_files)} 个Cost文件")

            for cost_file in cost_files:
                filename = cost_file.stem

                if self.debug:
                    print(f"  解析文件: {cost_file.name}")

                # 解析文件名: Cost_{network}_{metric}_{layers}.txt
                parts = filename.split('_')

                if self.debug:
                    print(f"    分割结果: {parts}")

                if len(parts) >= 3:
                    # 提取网络名和层信息
                    metric = parts[-2]
                    layers = parts[-1]
                    network = '_'.join(parts[1:-2])

                    if self.debug:
                        print(f"    解析结果: network='{network}', metric='{metric}', layers='{layers}'")

                    if metric in CENTRALITY_CONFIGS:
                        if self.debug:
                            print(f"    ✅ 指标 {metric} 已在配置中")
                        available.append({
                            'network': network,
                            'layers': layers,
                            'step_dir': step_dir
                        })
                    elif self.debug:
                        print(f"    ❌ 指标 {metric} 不在配置中")
                elif self.debug:
                    print(f"    ❌ 文件名格式不符合预期")

        # 去重
        unique_data = []
        seen = set()
        for item in available:
            key = (item['network'], item['layers'])
            if key not in seen:
                seen.add(key)
                unique_data.append(item)

        return unique_data

    def _find_matching_files(self, step_dir, network_name, metric, layers):
        """智能查找匹配的文件，提高容错性"""
        # 标准命名
        standard_cost = f"Cost_{network_name}_{metric}_{layers}.txt"
        standard_lmcc = f"NormalizedLMCC_{network_name}_{metric}_{layers}.txt"

        cost_file = step_dir / standard_cost
        lmcc_file = step_dir / standard_lmcc

        # 如果标准命名存在，直接返回
        if cost_file.exists() and lmcc_file.exists():
            return cost_file, lmcc_file, True

        # 否则进行模糊匹配
        if self.debug:
            print(f"    标准文件不存在，尝试模糊匹配...")

        all_files = list(step_dir.glob("*.txt"))

        # 查找包含指标名和层信息的文件
        cost_candidates = []
        lmcc_candidates = []

        for file in all_files:
            filename = file.name.lower()
            metric_lower = metric.lower()
            layers_str = str(layers)

            if f"cost" in filename and metric_lower in filename and layers_str in filename:
                cost_candidates.append(file)
            elif f"lmcc" in filename and metric_lower in filename and layers_str in filename:
                lmcc_candidates.append(file)

        if self.debug:
            print(f"    找到Cost候选文件: {[f.name for f in cost_candidates]}")
            print(f"    找到LMCC候选文件: {[f.name for f in lmcc_candidates]}")

        if cost_candidates and lmcc_candidates:
            return cost_candidates[0], lmcc_candidates[0], True

        return None, None, False

    def plot_single_comparison(self, network_name, layers, step_ratio=0.0,
                               subplot_label='a', xlim=0.6):
        """
        绘制单个网络的所有中心性指标对比图（图例左下角版本）
        ✅ 完全修复标记点显示问题
        ✅ 图例位置改为左下角
        ✅ 智能文件匹配

        参数:
            network_name: 网络名称
            layers: 层组合（如'12'）
            step_ratio: StepRatio值
            subplot_label: 子图标签（小写字母）
            xlim: x轴范围
        """
        step_dir = self.data_dir / f"StepRatio_{step_ratio:.4f}"

        if not step_dir.exists():
            print(f"警告: 目录不存在 {step_dir}")
            return

        # 使用单栏宽度: 3.5英寸 (89mm)
        fig, ax = plt.subplots(figsize=(3.5, 2.8))

        plot_count = 0

        print(f"\n绘制网络: {network_name}, 层: {layers}")
        if self.debug:
            print(f"数据目录: {step_dir}")
            # 列出目录中的所有文件
            all_files = list(step_dir.glob("*.txt"))
            print(f"目录中共有 {len(all_files)} 个txt文件")
        print("-" * 60)

        # 绘制每个中心性指标
        for metric, config in CENTRALITY_CONFIGS.items():
            if self.debug:
                print(f"  查找 {metric}:")

            # 使用智能文件匹配
            cost_file, lmcc_file, found = self._find_matching_files(step_dir, network_name, metric, layers)

            if not found:
                if self.debug:
                    print(f"  跳过 {metric}: 找不到匹配的文件")
                else:
                    print(f"  跳过 {metric}: 文件不存在")
                continue

            if self.debug:
                print(f"    ✅ 使用文件: {cost_file.name}, {lmcc_file.name}")

            x_values = read_values(cost_file)
            y_values = read_values(lmcc_file)

            if not x_values or not y_values:
                print(f"  跳过 {metric}: 数据为空")
                continue

            # 确保数据长度一致
            min_len = min(len(x_values), len(y_values))
            x_values = x_values[:min_len]
            y_values = y_values[:min_len]

            # ✅ 修复后的标记间隔计算 - 分级控制
            data_len = len(x_values)
            if data_len <= 30:
                mark_every = 1  # 30个点以下：全部显示
            elif data_len <= 100:
                mark_every = 3  # 100个点以下：每3个显示1个
            elif data_len <= 300:
                mark_every = 8  # 300个点以下：每8个显示1个
            elif data_len <= 1000:
                mark_every = 15  # 1000个点以下：每15个显示1个
            elif data_len <= 3000:
                mark_every = 40  # 3000个点以下：每40个显示1个
            else:
                mark_every = max(data_len // 60, 1)  # ✅ 大型网络：显示约60个标记

            expected_markers = data_len // mark_every
            print(f"  {config['label']:18s}: 数据点={data_len:4d}, "
                  f"标记间隔={mark_every:3d}, 预计标记数={expected_markers:3d}")

            # ✅ 增强的绘图参数 - 标记更大更清晰
            ax.plot(x_values, y_values,
                    label=config['label'],
                    color=config['color'],
                    linewidth=1.5,
                    marker=config['marker'],
                    markersize=5,
                    markevery=mark_every,
                    markerfacecolor=config['color'],
                    markeredgecolor='white',
                    markeredgewidth=0.8,
                    linestyle=config['linestyle'],
                    alpha=0.9,
                    zorder=10)
            plot_count += 1

        # 坐标轴标签
        ax.set_xlabel('Fraction of removed nodes', fontsize=10)
        ax.set_ylabel('Normalized LMCC', fontsize=10)

        # ✅ 图例 - 改为左下角，使用3列适配更多指标
        if plot_count > 0:
            ax.legend(loc='lower left', frameon=True, framealpha=0.9,
                      edgecolor='gray', fancybox=False, ncol=3,
                      columnspacing=0.6, handlelength=1.2,
                      handletextpad=0.4, fontsize=6)

        # 子图标签 - 左上角外侧
        fig.text(0.02, 0.98, f'({subplot_label})', fontsize=11,
                 fontweight='bold', va='top', ha='left')

        # 坐标轴范围和网格
        ax.set_xlim(0, xlim)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)

        # 去除顶部和右侧边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()

        filename = f"{network_name}_layers{layers}_comparison.pdf"
        plt.savefig(self.output_dir / filename, dpi=600, bbox_inches='tight',
                    format='pdf', transparent=False)
        # 同时保存PNG版本
        filename_png = f"{network_name}_layers{layers}_comparison.png"
        plt.savefig(self.output_dir / filename_png, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"\n✅ 已保存: {filename} 和 {filename_png}")
        print("-" * 60)

    def plot_audc_comparison(self, step_ratio=0.0):
        """
        从summary文件读取AUDC并绘制对比图（符合子刊标准）

        参数:
            step_ratio: StepRatio值
        """
        step_dir = self.data_dir / f"StepRatio_{step_ratio:.4f}"

        # 查找所有summary文件
        summary_files = list(step_dir.glob("summary_*.csv"))

        if not summary_files:
            print("警告: 未找到summary文件")
            return

        all_data = []
        for summary_file in summary_files:
            try:
                df = pd.read_csv(summary_file)
                # 从文件名提取网络名和层信息
                filename = summary_file.stem
                parts = filename.replace('summary_', '').split('_')
                if len(parts) >= 2:
                    network = '_'.join(parts[:-1])
                    layers = parts[-1]
                    df['network'] = network
                    df['layers'] = layers
                    all_data.append(df)
            except Exception as e:
                print(f"读取summary文件失败 {summary_file}: {e}")

        if not all_data:
            print("警告: 没有有效的summary数据")
            return

        df_all = pd.concat(all_data, ignore_index=True)

        # 绘制AUDC对比柱状图
        fig, ax = plt.subplots(figsize=(10, 4))  # 增加宽度以适应12个指标

        # 按网络分组
        networks = df_all['network'].unique()
        x = np.arange(len(CENTRALITY_CONFIGS))
        width = 0.75 / len(networks)

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

        for i, network in enumerate(networks):
            network_data = df_all[df_all['network'] == network]
            audc_values = []

            for metric in CENTRALITY_CONFIGS.keys():
                metric_data = network_data[network_data['method'] == metric]
                if not metric_data.empty:
                    audc_values.append(metric_data['audc'].values[0])
                else:
                    audc_values.append(0)

            offset = (i - len(networks) / 2) * width + width / 2
            bars = ax.bar(x + offset, audc_values, width,
                          label=f"{network} (L{network_data['layers'].iloc[0]})",
                          alpha=0.85, edgecolor='black', linewidth=0.5,
                          color=colors[i % len(colors)])

        ax.set_xlabel('Centrality measure', fontsize=10)
        ax.set_ylabel('AUDC', fontsize=10)

        metric_labels = [config['label'] for config in CENTRALITY_CONFIGS.values()]
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, rotation=45, ha='right', fontsize=8)

        ax.legend(fontsize=8, frameon=True, framealpha=0.9, edgecolor='gray',
                  loc='upper left')
        ax.grid(True, alpha=0.25, axis='y', linestyle='--', linewidth=0.5)

        # 去除顶部和右侧边框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()

        filename = "audc_comparison_barplot.pdf"
        plt.savefig(self.output_dir / filename, dpi=600, bbox_inches='tight', format='pdf')
        filename_png = "audc_comparison_barplot.png"
        plt.savefig(self.output_dir / filename_png, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"\n✅ 已保存: {filename} 和 {filename_png}")

        return df_all

    def plot_audc_heatmap(self, step_ratio=0.0):
        """绘制AUDC热力图（符合子刊标准）"""
        step_dir = self.data_dir / f"StepRatio_{step_ratio:.4f}"
        summary_files = list(step_dir.glob("summary_*.csv"))

        if not summary_files:
            print("警告: 未找到summary文件")
            return

        all_data = []
        for summary_file in summary_files:
            try:
                df = pd.read_csv(summary_file)
                filename = summary_file.stem
                parts = filename.replace('summary_', '').split('_')
                if len(parts) >= 2:
                    network = '_'.join(parts[:-1])
                    layers = parts[-1]
                    df['network'] = f"{network}_L{layers}"
                    all_data.append(df)
            except Exception as e:
                print(f"读取文件失败: {e}")

        if not all_data:
            return

        df_all = pd.concat(all_data, ignore_index=True)

        # 创建透视表
        pivot_data = df_all.pivot(index='method', columns='network', values='audc')

        # 重命名索引
        pivot_data.index = [CENTRALITY_CONFIGS.get(m, {'label': m})['label']
                            for m in pivot_data.index]

        fig, ax = plt.subplots(figsize=(8, 6))  # 增加尺寸适应12个指标

        # 使用专业配色
        sns.heatmap(pivot_data, annot=True, fmt='.4f', cmap='RdYlGn_r',
                    cbar_kws={'label': 'AUDC', 'shrink': 0.8},
                    linewidths=0.5, linecolor='white',
                    annot_kws={'fontsize': 8},
                    ax=ax)

        ax.set_xlabel('Network', fontsize=10)
        ax.set_ylabel('Centrality measure', fontsize=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

        plt.tight_layout()

        filename = "audc_heatmap.pdf"
        plt.savefig(self.output_dir / filename, dpi=600, bbox_inches='tight', format='pdf')
        filename_png = "audc_heatmap.png"
        plt.savefig(self.output_dir / filename_png, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"\n✅ 已保存: {filename} 和 {filename_png}")

    def plot_ranking_comparison(self, step_ratio=0.0):
        """绘制各指标排名对比（符合子刊标准）"""
        step_dir = self.data_dir / f"StepRatio_{step_ratio:.4f}"
        summary_files = list(step_dir.glob("summary_*.csv"))

        if not summary_files:
            return

        all_data = []
        for summary_file in summary_files:
            try:
                df = pd.read_csv(summary_file)
                filename = summary_file.stem
                parts = filename.replace('summary_', '').split('_')
                if len(parts) >= 2:
                    network = '_'.join(parts[:-1])
                    layers = parts[-1]
                    df['network'] = f"{network}_L{layers}"
                    all_data.append(df)
            except:
                continue

        if not all_data:
            return

        df_all = pd.concat(all_data, ignore_index=True)

        # 计算排名
        rankings = []
        for network in df_all['network'].unique():
            network_data = df_all[df_all['network'] == network].copy()
            network_data['rank'] = network_data['audc'].rank(method='min')
            rankings.append(network_data)

        df_rank = pd.concat(rankings)
        pivot_rank = df_rank.pivot(index='method', columns='network', values='rank')

        # 重命名
        pivot_rank.index = [CENTRALITY_CONFIGS.get(m, {'label': m})['label']
                            for m in pivot_rank.index]

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(pivot_rank, annot=True, fmt='.0f', cmap='RdYlGn',
                    cbar_kws={'label': 'Rank', 'shrink': 0.8},
                    linewidths=0.5, linecolor='white',
                    vmin=1, vmax=12,
                    annot_kws={'fontsize': 8},
                    ax=ax)

        ax.set_xlabel('Network', fontsize=10)
        ax.set_ylabel('Centrality measure', fontsize=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

        plt.tight_layout()

        filename = "ranking_comparison.pdf"
        plt.savefig(self.output_dir / filename, dpi=600, bbox_inches='tight', format='pdf')
        filename_png = "ranking_comparison.png"
        plt.savefig(self.output_dir / filename_png, dpi=600, bbox_inches='tight')
        plt.close()
        print(f"\n✅ 已保存: {filename} 和 {filename_png}")

    def generate_all_visualizations(self, step_ratio=0.0):
        """生成所有可视化图表"""
        print("\n" + "=" * 80)
        print("开始生成可视化图表（12种指标增强版）...")
        print("=" * 80 + "\n")

        if not self.available_data:
            print("错误: 未找到任何数据")
            return

        # 1. 为每组数据生成对比图
        print("=" * 80)
        print("1. 生成各数据集的指标对比图")
        print("=" * 80)
        for idx, data_info in enumerate(self.available_data):
            subplot_label = chr(97 + idx)  # a, b, c...
            self.plot_single_comparison(
                data_info['network'],
                data_info['layers'],
                step_ratio=step_ratio,
                subplot_label=subplot_label
            )

        # 2. 生成AUDC对比柱状图
        print("\n" + "=" * 80)
        print("2. 生成AUDC对比柱状图")
        print("=" * 80)
        self.plot_audc_comparison(step_ratio=step_ratio)

        # 3. 生成AUDC热力图
        print("\n" + "=" * 80)
        print("3. 生成AUDC热力图")
        print("=" * 80)
        self.plot_audc_heatmap(step_ratio=step_ratio)

        # 4. 生成排名对比
        print("\n" + "=" * 80)
        print("4. 生成排名对比图")
        print("=" * 80)
        self.plot_ranking_comparison(step_ratio=step_ratio)

        print("\n" + "=" * 80)
        print(f"✅ 所有可视化图表已生成完毕")
        print(f"📁 保存位置: {self.output_dir}")
        print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='shi.py结果可视化工具（12种指标增强版）'
    )
    parser.add_argument('-i', '--input', required=True,
                        help='shi.py的输出目录路径')
    parser.add_argument('-o', '--output',
                        default='./shi_visualization_output',
                        help='可视化输出目录')
    parser.add_argument('--step-ratio', type=float, default=0.0,
                        help='StepRatio值（默认0.0）')
    parser.add_argument('--debug', action='store_true',
                        help='显示详细调试信息')

    args = parser.parse_args()

    # 创建可视化器
    visualizer = ShiResultVisualizer(
        data_dir=args.input,
        output_dir=args.output,
        debug=args.debug
    )

    # 生成所有可视化
    visualizer.generate_all_visualizations(step_ratio=args.step_ratio)


if __name__ == "__main__":
    # ========== 直接运行模式 ==========
    # 如果直接运行此脚本，使用下面的配置
    # 如果通过命令行运行，注释掉下面的代码，使用 main()

    data_dir = "E:/traderank/钴产业链/结果3/真实网络/homo_test/"
    output_dir = "E:/traderank/钴产业链/结果3/shi_visualization_output/"

    visualizer = ShiResultVisualizer(
        data_dir=data_dir,
        output_dir=output_dir,
        debug=True  # 启用调试模式
    )

    visualizer.generate_all_visualizations(step_ratio=0.0)

    # ========== 命令行模式 ==========
    # 取消下面的注释以使用命令行参数
    # main()

    # 命令行使用示例:
    # python shi_visualization.py -i "数据目录" -o "输出目录" --step-ratio 0.0 --debug