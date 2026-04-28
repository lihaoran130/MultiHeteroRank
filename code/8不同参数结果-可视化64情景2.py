"""
合并版完整可视化代码：同时读取两个数据源 + 细分异质性类别
========================================================
主要改进：
1. 支持同时读取代码1和代码2导出的数据
2. 合并12个中心性指标进行对比可视化
3. ⭐ 细分异质性类别为8类：
   - Homogeneous (同质基线)
   - Single: Node only (仅节点异质性)
   - Single: Weight only (仅权重异质性)
   - Single: Degree only (仅度分布异质性)
   - Double: Node+Weight (节点+权重)
   - Double: Node+Degree (节点+度分布)
   - Double: Weight+Degree (权重+度分布)
   - Triple: Node+Weight+Degree (三重异质性)
4. 输出SVG和PDF格式的可编辑矢量图
5. 将DomiRank改名为MultiHeteroRank

数据源1(代码1): 8个指标 - multilayer_domirank, degree_centrality, pagerank,
                        betweenness, closeness, collective_influence,
                        eigenvector, weighted_degree_centrality

数据源2(代码2): 4个指标 - MultilayerPageRank, MultilayerEigenvector,
                        MultilayerBetweenness, CoupledPageRank
========================================================
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from pathlib import Path
import warnings
from collections import defaultdict
import itertools

warnings.filterwarnings('ignore')

# 字体配置
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 启用矢量图输出
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42

FONT_TITLE = {'family': 'Times New Roman', 'weight': 'bold', 'size': 10}
FONT_LABEL = {'family': 'Times New Roman', 'weight': 'normal', 'size': 9}
FONT_LEGEND = {'family': 'Times New Roman', 'weight': 'normal', 'size': 7}


class MergedFileVisualizer:
    """合并多数据源的可视化器：同时从代码1和代码2的结果文件夹读取数据"""

    def __init__(self, result_folder_1, result_folder_2, output_path):
        """
        初始化合并可视化器

        Parameters:
        -----------
        result_folder_1 : str
            代码1的结果文件夹路径（包含8个基础中心性指标）
        result_folder_2 : str
            代码2的结果文件夹路径（包含4个张量中心性指标）
        output_path : str
            输出图表的路径
        """
        self.result_folder_1 = Path(result_folder_1)
        self.result_folder_2 = Path(result_folder_2)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)

        # ════════════════ 中心性指标配置（合并两个数据源） ══════════════════

        # 数据源1的中心性指标（代码1）
        self.centrality_metrics_source1 = [
            'multilayer_domirank', 'degree_centrality', 'pagerank',
            'betweenness', 'closeness', 'collective_influence',
            'eigenvector', 'weighted_degree_centrality'
        ]

        # 数据源2的中心性指标（代码2）
        self.centrality_metrics_source2 = [
            'MultilayerPageRank', 'MultilayerEigenvector',
            'MultilayerBetweenness', 'CoupledPageRank'
        ]

        # 合并后的所有中心性指标
        self.centrality_metrics = self.centrality_metrics_source1 + self.centrality_metrics_source2

        # 指标到数据源的映射
        self.metric_to_source = {}
        for metric in self.centrality_metrics_source1:
            self.metric_to_source[metric] = 'source1'
        for metric in self.centrality_metrics_source2:
            self.metric_to_source[metric] = 'source2'

        # 指标显示名称映射（修改：将DomiRank改为MultiHeteroRank）
        self.metric_names = {
            # 数据源1的指标
            'multilayer_domirank': 'MultiHeteroRank',
            'degree_centrality': 'Degree',
            'pagerank': 'PageRank',
            'betweenness': 'Between',
            'closeness': 'Close',
            'collective_influence': 'CI',
            'eigenvector': 'Eigen',
            'weighted_degree_centrality': 'WDegree',
            # 数据源2的指标
            'MultilayerPageRank': 'ML-PageRank',
            'MultilayerEigenvector': 'ML-Eigen',
            'MultilayerBetweenness': 'ML-Between',
            'CoupledPageRank': 'CoupledPR'
        }

        # 指标颜色映射（12个指标）
        self.metric_colors = {
            # 数据源1的指标（原有8个）
            'multilayer_domirank': '#e41a1c',  # 红色
            'degree_centrality': '#377eb8',  # 蓝色
            'pagerank': '#4daf4a',  # 绿色
            'betweenness': '#984ea3',  # 紫色
            'closeness': '#ff7f00',  # 橙色
            'collective_influence': '#ffff33',  # 黄色
            'eigenvector': '#a65628',  # 棕色
            'weighted_degree_centrality': '#f781bf',  # 粉色
            # 数据源2的指标（新增4个）
            'MultilayerPageRank': '#66c2a5',  # 青绿色
            'MultilayerEigenvector': '#fc8d62',  # 珊瑚色
            'MultilayerBetweenness': '#8da0cb',  # 淡蓝紫色
            'CoupledPageRank': '#e78ac3'  # 玫红色
        }

        # 异质性模式定义 - 只包含1234
        self.nh_patterns = ['NH1_同质规模', 'NH2_递增规模', 'NH3_递减规模', 'NH4_中间层大']
        self.wh_patterns = ['WH1_同质权重', 'WH2_递增权重', 'WH3_递减权重', 'WH4_中间高权重']
        self.dh_patterns = ['DH1_同质拓扑', 'DH2_递增异质性', 'DH3_递减异质性', 'DH4_中间高异质性']

        # ════════════════ 细分异质性类别定义（8类） ══════════════════
        self.detailed_categories = [
            'Homogeneous',  # 同质基线
            'Single_Node',  # 仅节点异质性
            'Single_Weight',  # 仅权重异质性
            'Single_Degree',  # 仅度分布异质性
            'Double_Node_Weight',  # 节点+权重
            'Double_Node_Degree',  # 节点+度分布
            'Double_Weight_Degree',  # 权重+度分布
            'Triple_All'  # 三重异质性
        ]

        self.detailed_category_names = {
            'Homogeneous': 'Homogeneous\n(Baseline)',
            'Single_Node': 'Single: Node\n(N heterogeneity)',
            'Single_Weight': 'Single: Weight\n(W heterogeneity)',
            'Single_Degree': 'Single: Degree\n(D heterogeneity)',
            'Double_Node_Weight': 'Double: N+W\n(Node+Weight)',
            'Double_Node_Degree': 'Double: N+D\n(Node+Degree)',
            'Double_Weight_Degree': 'Double: W+D\n(Weight+Degree)',
            'Triple_All': 'Triple: N+W+D\n(All heterogeneity)'
        }

        # 类别简短名称（用于标题等）
        self.detailed_category_short_names = {
            'Homogeneous': 'Homogeneous',
            'Single_Node': 'Single: Node',
            'Single_Weight': 'Single: Weight',
            'Single_Degree': 'Single: Degree',
            'Double_Node_Weight': 'Double: N+W',
            'Double_Node_Degree': 'Double: N+D',
            'Double_Weight_Degree': 'Double: W+D',
            'Triple_All': 'Triple: N+W+D'
        }

        # 扫描可用的组合和重复次数（从两个数据源）
        print("正在扫描攻击结果文件夹...")
        print(f"  数据源1: {self.result_folder_1}")
        print(f"  数据源2: {self.result_folder_2}")

        self.available_combos_source1 = self._scan_available_combinations(self.result_folder_1)
        self.available_combos_source2 = self._scan_available_combinations(self.result_folder_2)

        # 合并可用组合（取交集，确保两个数据源都有数据）
        self.available_combos = self._merge_available_combinations()

        print(f"数据源1发现 {len(self.available_combos_source1)} 个有效组合")
        print(f"数据源2发现 {len(self.available_combos_source2)} 个有效组合")
        print(f"合并后共 {len(self.available_combos)} 个有效组合")

        # 打印各细分类别的组合数量
        self._print_category_statistics()

    def _print_category_statistics(self):
        """打印各细分类别的统计信息"""
        print("\n细分异质性类别统计:")
        all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())

        for cat in self.detailed_categories:
            count = sum(1 for combo in all_combo_keys
                        if self._classify_scenario_detailed(combo[0], combo[1], combo[2]) == cat)
            print(f"  {self.detailed_category_short_names[cat]}: {count} 个组合")

    def _scan_available_combinations(self, result_folder):
        """扫描结果文件夹中所有可用的组合"""
        available = defaultdict(set)

        if not result_folder.exists():
            print(f"警告: 结果文件夹不存在 {result_folder}")
            return available

        # 扫描所有子文件夹
        for subfolder in result_folder.iterdir():
            if not subfolder.is_dir():
                continue

            # 解析文件夹名称格式: NH*_WH*_DH*_rep*
            folder_name = subfolder.name
            parts = folder_name.split('_')

            try:
                # 提取NH, WH, DH, rep
                nh = '_'.join(parts[0:2])
                wh = '_'.join(parts[2:4])
                dh = '_'.join(parts[4:6])
                rep_str = parts[6] if len(parts) > 6 else 'rep0'
                rep = int(rep_str.replace('rep', ''))

                combo_key = (nh, wh, dh)
                available[combo_key].add(rep)

            except Exception as e:
                continue

        return available

    def _merge_available_combinations(self):
        """合并两个数据源的可用组合"""
        merged = defaultdict(set)

        # 取两个数据源的组合的交集
        common_combos = set(self.available_combos_source1.keys()) & set(self.available_combos_source2.keys())

        for combo_key in common_combos:
            # 取两个数据源重复次数的交集
            common_reps = self.available_combos_source1[combo_key] & self.available_combos_source2[combo_key]
            if common_reps:
                merged[combo_key] = common_reps

        # 如果没有交集，则取并集（允许部分指标缺失）
        if len(merged) == 0:
            print("警告: 两个数据源没有共同的组合，将使用并集")
            all_combos = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            for combo_key in all_combos:
                reps1 = self.available_combos_source1.get(combo_key, set())
                reps2 = self.available_combos_source2.get(combo_key, set())
                merged[combo_key] = reps1 | reps2

        return merged

    def _get_result_folder_for_metric(self, metric):
        """根据指标获取对应的结果文件夹"""
        if self.metric_to_source[metric] == 'source1':
            return self.result_folder_1
        else:
            return self.result_folder_2

    def _get_available_combos_for_metric(self, metric):
        """根据指标获取对应数据源的可用组合"""
        if self.metric_to_source[metric] == 'source1':
            return self.available_combos_source1
        else:
            return self.available_combos_source2

    def _read_attack_curve(self, nh, wh, dh, rep, omega, metric):
        """读取单个攻击曲线文件（根据指标从对应数据源读取）"""
        result_folder = self._get_result_folder_for_metric(metric)

        combo_name = f"{nh}_{wh}_{dh}_rep{rep}"
        result_dir = result_folder / combo_name

        cost_file = result_dir / f"cost_{metric}_omega{omega:.1f}.txt"
        lmcc_file = result_dir / f"MaxCCList_{metric}_omega{omega:.1f}.txt"

        if not cost_file.exists() or not lmcc_file.exists():
            return None, None

        try:
            with open(cost_file, 'r') as f:
                cost_values = [float(line.strip()) for line in f if line.strip()]
            with open(lmcc_file, 'r') as f:
                lmcc_values = [float(line.strip()) for line in f if line.strip()]

            if len(cost_values) != len(lmcc_values):
                print(f"警告: 长度不匹配 {combo_name} {metric}")
                return None, None

            return np.array(cost_values), np.array(lmcc_values)
        except Exception as e:
            return None, None

    def _aggregate_repeats(self, nh, wh, dh, omega, metric):
        """聚合某个组合的所有重复实验（从对应数据源）"""
        available_combos = self._get_available_combos_for_metric(metric)
        combo_key = (nh, wh, dh)

        if combo_key not in available_combos:
            return None, None, None

        repeats = available_combos[combo_key]
        all_costs = []
        all_lmccs = []

        for rep in repeats:
            cost, lmcc = self._read_attack_curve(nh, wh, dh, rep, omega, metric)
            if cost is not None and lmcc is not None:
                all_costs.append(cost)
                all_lmccs.append(lmcc)

        if len(all_costs) == 0:
            return None, None, None

        # 对齐到最短长度
        min_length = min(len(c) for c in all_costs)
        all_costs_aligned = [c[:min_length] for c in all_costs]
        all_lmccs_aligned = [l[:min_length] for l in all_lmccs]

        avg_cost = np.mean(all_costs_aligned, axis=0)
        avg_lmcc = np.mean(all_lmccs_aligned, axis=0)
        std_lmcc = np.std(all_lmccs_aligned, axis=0)

        return avg_cost, avg_lmcc, std_lmcc

    def _classify_scenario(self, nh, wh, dh):
        """将场景分类为4大类（保留原有功能）"""
        is_nh_homo = (nh == 'NH1_同质规模')
        is_wh_homo = (wh == 'WH1_同质权重')
        is_dh_homo = (dh == 'DH1_同质拓扑')

        hetero_count = sum([not is_nh_homo, not is_wh_homo, not is_dh_homo])

        if hetero_count == 0:
            return 'Homogeneous'
        elif hetero_count == 1:
            return 'Single_Heterogeneity'
        elif hetero_count == 2:
            return 'Double_Heterogeneity'
        else:
            return 'Triple_Heterogeneity'

    def _classify_scenario_detailed(self, nh, wh, dh):
        """
        ⭐ 将场景细分为8类

        Returns:
        --------
        str : 细分类别名称
            - 'Homogeneous': 同质基线
            - 'Single_Node': 仅节点异质性
            - 'Single_Weight': 仅权重异质性
            - 'Single_Degree': 仅度分布异质性
            - 'Double_Node_Weight': 节点+权重
            - 'Double_Node_Degree': 节点+度分布
            - 'Double_Weight_Degree': 权重+度分布
            - 'Triple_All': 三重异质性
        """
        is_nh_homo = (nh == 'NH1_同质规模')
        is_wh_homo = (wh == 'WH1_同质权重')
        is_dh_homo = (dh == 'DH1_同质拓扑')

        # 判断哪些维度是异质的
        has_node_hetero = not is_nh_homo
        has_weight_hetero = not is_wh_homo
        has_degree_hetero = not is_dh_homo

        hetero_count = sum([has_node_hetero, has_weight_hetero, has_degree_hetero])

        if hetero_count == 0:
            return 'Homogeneous'
        elif hetero_count == 1:
            if has_node_hetero:
                return 'Single_Node'
            elif has_weight_hetero:
                return 'Single_Weight'
            else:
                return 'Single_Degree'
        elif hetero_count == 2:
            if has_node_hetero and has_weight_hetero:
                return 'Double_Node_Weight'
            elif has_node_hetero and has_degree_hetero:
                return 'Double_Node_Degree'
            else:
                return 'Double_Weight_Degree'
        else:
            return 'Triple_All'

    def _get_scenario_short_name(self, nh, wh, dh):
        """获取场景简称"""
        nh_short = nh.split('_')[0]
        wh_short = wh.split('_')[0]
        dh_short = dh.split('_')[0]
        return f"{nh_short}_{wh_short}_{dh_short}"

    def _save_figure(self, fig, filename_base):
        """保存图表为多种格式（PNG、SVG、PDF）"""
        formats = ['png', 'svg', 'pdf']
        for fmt in formats:
            filepath = self.output_path / f"{filename_base}.{fmt}"
            if fmt == 'png':
                fig.savefig(filepath, dpi=300, bbox_inches='tight')
            else:
                fig.savefig(filepath, format=fmt, bbox_inches='tight')
            print(f"  - 已保存: {filepath.name}")

    def plot_64_lmcc_scenarios(self, omega=0.6):
        """绘制64个LMCC场景子图（16行×4列）- 合并12个指标"""
        print(f"\n生成64个LMCC场景子图 (omega={omega})...")

        fig = plt.figure(figsize=(24, 64))
        subplot_idx = 0

        for nh in self.nh_patterns:
            for wh in self.wh_patterns:
                for dh in self.dh_patterns:
                    subplot_idx += 1
                    ax = fig.add_subplot(16, 4, subplot_idx)

                    combo_key = (nh, wh, dh)

                    # 检查数据是否存在
                    has_data = (combo_key in self.available_combos_source1 or
                                combo_key in self.available_combos_source2)

                    if not has_data:
                        ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                                transform=ax.transAxes, fontsize=8)
                        ax.set_title(self._get_scenario_short_name(nh, wh, dh), fontsize=8)
                        continue

                    # 绘制每个中心性指标的曲线
                    curves_plotted = 0
                    for metric in self.centrality_metrics:
                        avg_cost, avg_lmcc, std_lmcc = self._aggregate_repeats(
                            nh, wh, dh, omega, metric
                        )

                        if avg_cost is not None and avg_lmcc is not None:
                            ax.plot(
                                avg_cost, avg_lmcc,
                                color=self.metric_colors.get(metric, 'gray'),
                                linewidth=1.2,
                                alpha=0.85,
                                label=self.metric_names[metric]
                            )
                            curves_plotted += 1

                    if curves_plotted == 0:
                        ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                                transform=ax.transAxes, fontsize=8)

                    # 格式化
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1.05)

                    # 添加细分类别标签
                    detailed_cat = self._classify_scenario_detailed(nh, wh, dh)
                    short_cat = self.detailed_category_short_names[detailed_cat]
                    ax.set_title(f"{self._get_scenario_short_name(nh, wh, dh)}\n[{short_cat}]", fontsize=7)
                    ax.grid(True, alpha=0.2, linewidth=0.5)

                    # 边缘显示标签
                    if subplot_idx % 4 == 1:
                        ax.set_ylabel('LMCC', fontsize=7)
                    else:
                        ax.set_yticklabels([])

                    if subplot_idx > 60:
                        ax.set_xlabel('Cost', fontsize=7)
                    else:
                        ax.set_xticklabels([])

                    ax.tick_params(labelsize=6)

        # 总标题和图例
        n_repeats = max(
            max((len(reps) for reps in self.available_combos_source1.values()), default=0),
            max((len(reps) for reps in self.available_combos_source2.values()), default=0)
        )
        fig.suptitle(f'64 Scenarios LMCC Curves - Merged 12 Metrics (ω={omega}, n={n_repeats})',
                     fontsize=16, fontweight='bold', y=0.995)

        # 创建图例
        legend_elements = [
            plt.Line2D([0], [0], color=self.metric_colors[m], lw=2,
                       label=self.metric_names[m])
            for m in self.centrality_metrics
        ]
        fig.legend(handles=legend_elements, loc='upper center', ncol=6,
                   bbox_to_anchor=(0.5, 0.992), fontsize=9)

        plt.tight_layout(rect=[0, 0, 1, 0.985])

        filename_base = f"64_lmcc_scenarios_merged_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存64场景图")

    def plot_8_category_lmcc(self, omega=0.6):
        """⭐ 绘制8个细分类别LMCC汇总图"""
        print(f"\n生成8类别细分LMCC汇总图 (omega={omega})...")

        fig, axes = plt.subplots(2, 4, figsize=(24, 12))
        axes = axes.flatten()

        for idx, category in enumerate(self.detailed_categories):
            ax = axes[idx]
            cat_name = self.detailed_category_names[category]

            # 收集该类别的所有组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario_detailed(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            # 对每个指标，聚合该类别的所有组合
            for metric in self.centrality_metrics:
                all_costs_metric = []
                all_lmccs_metric = []

                for nh, wh, dh in category_combos:
                    avg_cost, avg_lmcc, _ = self._aggregate_repeats(
                        nh, wh, dh, omega, metric
                    )

                    if avg_cost is not None and avg_lmcc is not None:
                        all_costs_metric.append(avg_cost)
                        all_lmccs_metric.append(avg_lmcc)

                if len(all_costs_metric) > 0:
                    # 对齐并平均
                    min_length = min(len(c) for c in all_costs_metric)
                    aligned_costs = [c[:min_length] for c in all_costs_metric]
                    aligned_lmccs = [l[:min_length] for l in all_lmccs_metric]

                    final_cost = np.mean(aligned_costs, axis=0)
                    final_lmcc = np.mean(aligned_lmccs, axis=0)
                    std_lmcc = np.std(aligned_lmccs, axis=0)

                    ax.plot(final_cost, final_lmcc,
                            label=self.metric_names[metric],
                            color=self.metric_colors[metric],
                            linewidth=2.0, alpha=0.9)

                    # 置信区间
                    ax.fill_between(final_cost,
                                    final_lmcc - std_lmcc,
                                    final_lmcc + std_lmcc,
                                    color=self.metric_colors[metric],
                                    alpha=0.1)

            ax.set_xlabel('Cost', fontdict=FONT_LABEL)
            ax.set_ylabel('LMCC', fontdict=FONT_LABEL)
            ax.set_title(f"{cat_name}\n(n={len(category_combos)} combos)", fontsize=9, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)

        # 创建统一图例
        legend_elements = [
            plt.Line2D([0], [0], color=self.metric_colors[m], lw=2,
                       label=self.metric_names[m])
            for m in self.centrality_metrics
        ]
        fig.legend(handles=legend_elements, loc='upper center', ncol=6,
                   bbox_to_anchor=(0.5, 0.02), fontsize=9)

        n_repeats = max(
            max((len(reps) for reps in self.available_combos_source1.values()), default=0),
            max((len(reps) for reps in self.available_combos_source2.values()), default=0)
        )
        plt.suptitle(f'8 Detailed Categories: LMCC Curves (ω={omega}, n={n_repeats})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0.05, 1, 0.96])

        filename_base = f"8_category_detailed_lmcc_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存8类别细分LMCC图")

    def plot_8_category_violin(self, omega=0.6):
        """⭐ 绘制8个细分类别AUDC小提琴图"""
        print(f"\n生成8类别细分小提琴图 (omega={omega})...")

        fig, axes = plt.subplots(2, 4, figsize=(28, 14))
        axes = axes.flatten()

        for idx, category in enumerate(self.detailed_categories):
            ax = axes[idx]
            cat_name = self.detailed_category_short_names[category]

            # 收集该类别的所有组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario_detailed(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            # 收集每个指标的AUDC值
            metric_audc_data = {metric: [] for metric in self.centrality_metrics}

            for nh, wh, dh in category_combos:
                for metric in self.centrality_metrics:
                    available_combos = self._get_available_combos_for_metric(metric)
                    combo_key = (nh, wh, dh)

                    if combo_key not in available_combos:
                        continue

                    repeats = available_combos[combo_key]

                    for rep in repeats:
                        cost, lmcc = self._read_attack_curve(nh, wh, dh, rep, omega, metric)
                        audc = self.calculate_audc(cost, lmcc)
                        if audc is not None:
                            metric_audc_data[metric].append(audc)

            # 准备小提琴图数据
            plot_data = []
            valid_positions = []
            for i, metric in enumerate(self.centrality_metrics):
                if len(metric_audc_data[metric]) > 0:
                    plot_data.append(metric_audc_data[metric])
                    valid_positions.append(i)

            if len(plot_data) > 0:
                parts = ax.violinplot(plot_data, positions=valid_positions,
                                      widths=0.7, showmeans=True, showmedians=True)

                # 着色
                for pc, pos in zip(parts['bodies'], valid_positions):
                    metric = self.centrality_metrics[pos]
                    pc.set_facecolor(self.metric_colors[metric])
                    pc.set_alpha(0.7)

                # 自定义线条
                for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
                    if partname in parts:
                        parts[partname].set_edgecolor('black')
                        parts[partname].set_linewidth(1.5 if partname == 'cmedians' else 1)

            ax.set_xticks(range(len(self.centrality_metrics)))
            ax.set_xticklabels([self.metric_names[m] for m in self.centrality_metrics],
                               rotation=45, ha='right', fontsize=7)
            ax.set_ylabel('AUDC', fontdict=FONT_LABEL)
            ax.set_title(f"{cat_name}\n(n={len(category_combos)})", fontsize=9, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

        n_repeats = max(
            max((len(reps) for reps in self.available_combos_source1.values()), default=0),
            max((len(reps) for reps in self.available_combos_source2.values()), default=0)
        )
        plt.suptitle(f'8 Detailed Categories: AUDC Violin Plots (ω={omega}, n={n_repeats})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()

        filename_base = f"8_category_detailed_violin_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存8类别细分小提琴图")

    def plot_single_heterogeneity_comparison(self, omega=0.6):
        """⭐ 绘制单一异质性对比图（3个子图：Node vs Weight vs Degree）"""
        print(f"\n生成单一异质性对比图 (omega={omega})...")

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))

        single_categories = ['Single_Node', 'Single_Weight', 'Single_Degree']
        single_names = ['Node Heterogeneity Only', 'Weight Heterogeneity Only', 'Degree Heterogeneity Only']

        for idx, (category, cat_name) in enumerate(zip(single_categories, single_names)):
            ax = axes[idx]

            # 收集该类别的所有组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario_detailed(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            # 对每个指标，聚合该类别的所有组合
            for metric in self.centrality_metrics:
                all_costs_metric = []
                all_lmccs_metric = []

                for nh, wh, dh in category_combos:
                    avg_cost, avg_lmcc, _ = self._aggregate_repeats(nh, wh, dh, omega, metric)
                    if avg_cost is not None and avg_lmcc is not None:
                        all_costs_metric.append(avg_cost)
                        all_lmccs_metric.append(avg_lmcc)

                if len(all_costs_metric) > 0:
                    min_length = min(len(c) for c in all_costs_metric)
                    aligned_costs = [c[:min_length] for c in all_costs_metric]
                    aligned_lmccs = [l[:min_length] for l in all_lmccs_metric]

                    final_cost = np.mean(aligned_costs, axis=0)
                    final_lmcc = np.mean(aligned_lmccs, axis=0)
                    std_lmcc = np.std(aligned_lmccs, axis=0)

                    ax.plot(final_cost, final_lmcc,
                            label=self.metric_names[metric],
                            color=self.metric_colors[metric],
                            linewidth=2.5, alpha=0.9)

                    ax.fill_between(final_cost,
                                    final_lmcc - std_lmcc,
                                    final_lmcc + std_lmcc,
                                    color=self.metric_colors[metric],
                                    alpha=0.15)

            ax.set_xlabel('Fraction of Removal Node Costs', fontdict=FONT_LABEL)
            ax.set_ylabel('Normalized LMCC', fontdict=FONT_LABEL)
            ax.set_title(f"{cat_name}\n(n={len(category_combos)} combos)", fontsize=11, fontweight='bold')
            ax.legend(prop={'size': 7}, loc='best', framealpha=0.9, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)

        plt.suptitle(f'Single Heterogeneity Comparison (ω={omega})',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename_base = f"single_heterogeneity_comparison_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存单一异质性对比图")

    def plot_double_heterogeneity_comparison(self, omega=0.6):
        """⭐ 绘制双重异质性对比图（3个子图：N+W vs N+D vs W+D）"""
        print(f"\n生成双重异质性对比图 (omega={omega})...")

        fig, axes = plt.subplots(1, 3, figsize=(21, 6))

        double_categories = ['Double_Node_Weight', 'Double_Node_Degree', 'Double_Weight_Degree']
        double_names = ['Node + Weight', 'Node + Degree', 'Weight + Degree']

        for idx, (category, cat_name) in enumerate(zip(double_categories, double_names)):
            ax = axes[idx]

            # 收集该类别的所有组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario_detailed(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            # 对每个指标，聚合该类别的所有组合
            for metric in self.centrality_metrics:
                all_costs_metric = []
                all_lmccs_metric = []

                for nh, wh, dh in category_combos:
                    avg_cost, avg_lmcc, _ = self._aggregate_repeats(nh, wh, dh, omega, metric)
                    if avg_cost is not None and avg_lmcc is not None:
                        all_costs_metric.append(avg_cost)
                        all_lmccs_metric.append(avg_lmcc)

                if len(all_costs_metric) > 0:
                    min_length = min(len(c) for c in all_costs_metric)
                    aligned_costs = [c[:min_length] for c in all_costs_metric]
                    aligned_lmccs = [l[:min_length] for l in all_lmccs_metric]

                    final_cost = np.mean(aligned_costs, axis=0)
                    final_lmcc = np.mean(aligned_lmccs, axis=0)
                    std_lmcc = np.std(aligned_lmccs, axis=0)

                    ax.plot(final_cost, final_lmcc,
                            label=self.metric_names[metric],
                            color=self.metric_colors[metric],
                            linewidth=2.5, alpha=0.9)

                    ax.fill_between(final_cost,
                                    final_lmcc - std_lmcc,
                                    final_lmcc + std_lmcc,
                                    color=self.metric_colors[metric],
                                    alpha=0.15)

            ax.set_xlabel('Fraction of Removal Node Costs', fontdict=FONT_LABEL)
            ax.set_ylabel('Normalized LMCC', fontdict=FONT_LABEL)
            ax.set_title(f"{cat_name}\n(n={len(category_combos)} combos)", fontsize=11, fontweight='bold')
            ax.legend(prop={'size': 7}, loc='best', framealpha=0.9, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)

        plt.suptitle(f'Double Heterogeneity Comparison (ω={omega})',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename_base = f"double_heterogeneity_comparison_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存双重异质性对比图")

    def plot_heterogeneity_progression(self, omega=0.6):
        """⭐ 绘制异质性递进对比图（从同质到单一到双重到三重）"""
        print(f"\n生成异质性递进对比图 (omega={omega})...")

        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        axes = axes.flatten()

        # 四个大类
        progression_categories = [
            (['Homogeneous'], 'Homogeneous (Baseline)'),
            (['Single_Node', 'Single_Weight', 'Single_Degree'], 'Single Heterogeneity\n(Node OR Weight OR Degree)'),
            (['Double_Node_Weight', 'Double_Node_Degree', 'Double_Weight_Degree'],
             'Double Heterogeneity\n(Any two combined)'),
            (['Triple_All'], 'Triple Heterogeneity\n(Node + Weight + Degree)')
        ]

        for idx, (cat_list, cat_name) in enumerate(progression_categories):
            ax = axes[idx]

            # 收集所有相关类别的组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario_detailed(nh, wh, dh) in cat_list
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            # 对每个指标，聚合该类别的所有组合
            for metric in self.centrality_metrics:
                all_costs_metric = []
                all_lmccs_metric = []

                for nh, wh, dh in category_combos:
                    avg_cost, avg_lmcc, _ = self._aggregate_repeats(nh, wh, dh, omega, metric)
                    if avg_cost is not None and avg_lmcc is not None:
                        all_costs_metric.append(avg_cost)
                        all_lmccs_metric.append(avg_lmcc)

                if len(all_costs_metric) > 0:
                    min_length = min(len(c) for c in all_costs_metric)
                    aligned_costs = [c[:min_length] for c in all_costs_metric]
                    aligned_lmccs = [l[:min_length] for l in all_lmccs_metric]

                    final_cost = np.mean(aligned_costs, axis=0)
                    final_lmcc = np.mean(aligned_lmccs, axis=0)
                    std_lmcc = np.std(aligned_lmccs, axis=0)

                    ax.plot(final_cost, final_lmcc,
                            label=self.metric_names[metric],
                            color=self.metric_colors[metric],
                            linewidth=2.5, alpha=0.9)

                    ax.fill_between(final_cost,
                                    final_lmcc - std_lmcc,
                                    final_lmcc + std_lmcc,
                                    color=self.metric_colors[metric],
                                    alpha=0.15)

            ax.set_xlabel('Fraction of Removal Node Costs', fontdict=FONT_LABEL)
            ax.set_ylabel('Normalized LMCC', fontdict=FONT_LABEL)
            ax.set_title(f"{cat_name}\n(n={len(category_combos)} combos)", fontsize=10, fontweight='bold')
            ax.legend(prop={'size': 7}, loc='best', framealpha=0.9, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)

        plt.suptitle(f'Heterogeneity Progression: From Homogeneous to Triple (ω={omega})',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        filename_base = f"heterogeneity_progression_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存异质性递进对比图")

    def calculate_audc(self, cost, lmcc):
        """计算AUDC（曲线下面积）"""
        if cost is None or lmcc is None or len(cost) < 2:
            return None
        return np.trapz(lmcc, cost)

    def plot_4_category_lmcc(self, omega=0.6):
        """绘制4类别LMCC汇总图（保留原有功能）"""
        print(f"\n生成4类别LMCC汇总图 (omega={omega})...")

        categories = ['Homogeneous', 'Single_Heterogeneity',
                      'Double_Heterogeneity', 'Triple_Heterogeneity']
        category_names = ['Homogeneous', 'Single Heterogeneity',
                          'Double Heterogeneity', 'Triple Heterogeneity']

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        axes = axes.flatten()

        for idx, (category, cat_name) in enumerate(zip(categories, category_names)):
            ax = axes[idx]

            # 收集该类别的所有组合
            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            for metric in self.centrality_metrics:
                all_costs_metric = []
                all_lmccs_metric = []

                for nh, wh, dh in category_combos:
                    avg_cost, avg_lmcc, _ = self._aggregate_repeats(nh, wh, dh, omega, metric)
                    if avg_cost is not None and avg_lmcc is not None:
                        all_costs_metric.append(avg_cost)
                        all_lmccs_metric.append(avg_lmcc)

                if len(all_costs_metric) > 0:
                    min_length = min(len(c) for c in all_costs_metric)
                    aligned_costs = [c[:min_length] for c in all_costs_metric]
                    aligned_lmccs = [l[:min_length] for l in all_lmccs_metric]

                    final_cost = np.mean(aligned_costs, axis=0)
                    final_lmcc = np.mean(aligned_lmccs, axis=0)
                    std_lmcc = np.std(aligned_lmccs, axis=0)

                    ax.plot(final_cost, final_lmcc,
                            label=self.metric_names[metric],
                            color=self.metric_colors[metric],
                            linewidth=2.5, alpha=0.9)

                    ax.fill_between(final_cost,
                                    final_lmcc - std_lmcc,
                                    final_lmcc + std_lmcc,
                                    color=self.metric_colors[metric],
                                    alpha=0.15)

            ax.set_xlabel('Fraction of Removal Node Costs', fontdict=FONT_LABEL)
            ax.set_ylabel('Normalized LMCC', fontdict=FONT_LABEL)
            ax.set_title(cat_name, fontdict=FONT_TITLE)
            ax.legend(prop={'size': 7}, loc='best', framealpha=0.9, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)

        n_repeats = max(
            max((len(reps) for reps in self.available_combos_source1.values()), default=0),
            max((len(reps) for reps in self.available_combos_source2.values()), default=0)
        )
        plt.suptitle(f'4 Category Summary: LMCC Curves (ω={omega}, n={n_repeats})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()

        filename_base = f"4_category_lmcc_merged_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存4类别LMCC图")

    def plot_4_category_violin(self, omega=0.6):
        """绘制4类别AUDC小提琴图（保留原有功能）"""
        print(f"\n生成4类别小提琴图 (omega={omega})...")

        categories = ['Homogeneous', 'Single_Heterogeneity',
                      'Double_Heterogeneity', 'Triple_Heterogeneity']
        category_names = ['Homogeneous', 'Single Heterogeneity',
                          'Double Heterogeneity', 'Triple Heterogeneity']

        fig, axes = plt.subplots(2, 2, figsize=(20, 14))
        axes = axes.flatten()

        for idx, (category, cat_name) in enumerate(zip(categories, category_names)):
            ax = axes[idx]

            all_combo_keys = set(self.available_combos_source1.keys()) | set(self.available_combos_source2.keys())
            category_combos = [
                (nh, wh, dh) for (nh, wh, dh) in all_combo_keys
                if self._classify_scenario(nh, wh, dh) == category
            ]

            if len(category_combos) == 0:
                ax.text(0.5, 0.5, 'No Data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)
                ax.set_title(cat_name, fontdict=FONT_TITLE)
                continue

            metric_audc_data = {metric: [] for metric in self.centrality_metrics}

            for nh, wh, dh in category_combos:
                for metric in self.centrality_metrics:
                    available_combos = self._get_available_combos_for_metric(metric)
                    combo_key = (nh, wh, dh)

                    if combo_key not in available_combos:
                        continue

                    repeats = available_combos[combo_key]

                    for rep in repeats:
                        cost, lmcc = self._read_attack_curve(nh, wh, dh, rep, omega, metric)
                        audc = self.calculate_audc(cost, lmcc)
                        if audc is not None:
                            metric_audc_data[metric].append(audc)

            plot_data = []
            valid_positions = []
            for i, metric in enumerate(self.centrality_metrics):
                if len(metric_audc_data[metric]) > 0:
                    plot_data.append(metric_audc_data[metric])
                    valid_positions.append(i)

            if len(plot_data) > 0:
                parts = ax.violinplot(plot_data, positions=valid_positions,
                                      widths=0.7, showmeans=True, showmedians=True)

                for pc, pos in zip(parts['bodies'], valid_positions):
                    metric = self.centrality_metrics[pos]
                    pc.set_facecolor(self.metric_colors[metric])
                    pc.set_alpha(0.7)

                for partname in ('cbars', 'cmins', 'cmaxes', 'cmedians'):
                    if partname in parts:
                        parts[partname].set_edgecolor('black')
                        parts[partname].set_linewidth(1.5 if partname == 'cmedians' else 1)

            ax.set_xticks(range(len(self.centrality_metrics)))
            ax.set_xticklabels([self.metric_names[m] for m in self.centrality_metrics],
                               rotation=45, ha='right', fontsize=8)
            ax.set_ylabel('AUDC', fontdict=FONT_LABEL)
            ax.set_title(cat_name, fontdict=FONT_TITLE)
            ax.grid(True, alpha=0.3, axis='y')

        n_repeats = max(
            max((len(reps) for reps in self.available_combos_source1.values()), default=0),
            max((len(reps) for reps in self.available_combos_source2.values()), default=0)
        )
        plt.suptitle(f'4 Category Summary: AUDC Violin Plots (ω={omega}, n={n_repeats})',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()

        filename_base = f"4_category_violin_merged_omega{omega:.1f}"
        self._save_figure(fig, filename_base)
        plt.close()
        print(f"[SUCCESS] 已保存4类别小提琴图")

    def generate_all_visualizations(self, omega_list=[0.6]):
        """生成所有可视化图表"""
        print("=" * 70)
        print("开始生成合并版完整可视化图表（含细分异质性类别）")
        print("  • 数据源1: 8个基础中心性指标")
        print("  • 数据源2: 4个张量中心性指标")
        print("  • 合并后: 12个中心性指标")
        print("  • 异质性分类: 8个细分类别")
        print("输出格式: PNG + SVG + PDF")
        print("=" * 70)

        for omega in omega_list:
            print(f"\n{'=' * 60}")
            print(f"=== 处理 omega={omega} ===")
            print(f"{'=' * 60}")

            # 1. 64个LMCC场景
            print("\n[1/8] 生成64个LMCC场景...")
            self.plot_64_lmcc_scenarios(omega)

            # 2. 4类别LMCC汇总（原有）
            print("\n[2/8] 生成4类别LMCC汇总...")
            self.plot_4_category_lmcc(omega)

            # 3. 4类别小提琴图（原有）
            print("\n[3/8] 生成4类别小提琴图...")
            self.plot_4_category_violin(omega)

            # 4. ⭐ 8个细分类别LMCC图
            print("\n[4/8] 生成8类别细分LMCC图...")
            self.plot_8_category_lmcc(omega)

            # 5. ⭐ 8个细分类别小提琴图
            print("\n[5/8] 生成8类别细分小提琴图...")
            self.plot_8_category_violin(omega)

            # 6. ⭐ 单一异质性对比图
            print("\n[6/8] 生成单一异质性对比图...")
            self.plot_single_heterogeneity_comparison(omega)

            # 7. ⭐ 双重异质性对比图
            print("\n[7/8] 生成双重异质性对比图...")
            self.plot_double_heterogeneity_comparison(omega)

            # 8. ⭐ 异质性递进对比图
            print("\n[8/8] 生成异质性递进对比图...")
            self.plot_heterogeneity_progression(omega)

        print("\n" + "=" * 70)
        print(f"[COMPLETE] 所有图表已保存至: {self.output_path}")
        print("每个图表包含3个文件: .png (高分辨率位图), .svg (矢量图), .pdf (矢量图)")
        print("=" * 70)


def main():
    """主函数"""
    # ════════════════ 配置路径（请根据实际情况修改） ══════════════════

    # 数据源1: 代码1的输出路径（8个基础中心性指标）
    result_folder_1 = 'D:/traderank/钴产业链/gmm_attack_results_single_node2/'

    # 数据源2: 代码2的输出路径（4个张量中心性指标）
    result_folder_2 = 'D:/traderank/钴产业链/gmm_attack_results_tensor_three_layer_3N/'

    # 输出路径
    output_path = 'D:/traderank/钴产业链/visualizations_64_merged_detailed/'

    # 检查路径
    if not os.path.exists(result_folder_1):
        print(f"警告: 数据源1文件夹不存在 {result_folder_1}")
    if not os.path.exists(result_folder_2):
        print(f"警告: 数据源2文件夹不存在 {result_folder_2}")

    print("初始化合并版可视化工具（细分异质性类别版）...")
    visualizer = MergedFileVisualizer(result_folder_1, result_folder_2, output_path)

    # 生成所有可视化
    visualizer.generate_all_visualizations(
        omega_list=[0.2, 0.4, 0.6, 0.8, 1.0]
    )

    print("\n[SUCCESS] 可视化完成!")
    print(f"\n所有图表已保存至: {output_path}")
    print("\n生成内容（每个omega生成8种图表 × 3种格式）:")
    print("  • 64个LMCC场景子图（合并12个指标）")
    print("  • 4类别LMCC汇总图")
    print("  • 4类别AUDC小提琴图")
    print("  • ⭐ 8类别细分LMCC图（Homo/Single-N/W/D/Double-NW/ND/WD/Triple）")
    print("  • ⭐ 8类别细分小提琴图")
    print("  • ⭐ 单一异质性对比图（Node vs Weight vs Degree）")
    print("  • ⭐ 双重异质性对比图（N+W vs N+D vs W+D）")
    print("  • ⭐ 异质性递进对比图（Homo→Single→Double→Triple）")
    print("  • 总计: 5个omega × 8种图 × 3种格式 = 120个文件")


if __name__ == "__main__":
    main()