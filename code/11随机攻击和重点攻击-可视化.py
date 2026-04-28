"""
独立绘图模块 - 从保存的数据文件生成图形

使用方法:
1. 直接运行此脚本，修改底部的配置参数
2. 或在其他脚本中导入 plot_single_network_separate 函数

示例:
    python plot_results.py --data_dir ./results --network S.pombe --ratio 0.01
"""

import numpy as np
import matplotlib.pyplot as plt
import json
import pickle
import os
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========================================================================
# 样式配置 (可在此处修改样式)
# ========================================================================

def get_style_config():
    """
    获取绘图样式配置
    可以在此处修改颜色、线型、标记等
    """
    style_config = {
        # === 组1: MultiHeteroRank (突出显示) ===
        'multiheterorank': {
            'color': '#E41A1C',  # 鲜红色
            'linestyle': '-',  # 实线
            'linewidth': 3.5,  # 粗线
            'marker': '*',  # 星形标记
            'markersize': 10,
            'markevery': 4,
            'zorder': 10  # 最上层显示
        },

        # === 组2: 传统单层方法 (实线) ===
        'degree_centrality': {
            'color': '#377EB8',  # 蓝色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 'o',
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'weighted_degree_centrality': {
            'color': '#4DAF4A',  # 绿色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 's',  # 方形
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'pagerank': {
            'color': '#FF7F00',  # 橙色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': '^',  # 三角形
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'betweenness': {
            'color': '#984EA3',  # 紫色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 'D',  # 菱形
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'closeness': {
            'color': '#A65628',  # 棕色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 'v',  # 倒三角
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'eigenvector_centrality': {
            'color': '#F781BF',  # 粉色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 'p',  # 五边形
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },
        'collective_influence': {
            'color': '#666666',  # 深灰色
            'linestyle': '-',
            'linewidth': 2.0,
            'marker': 'h',  # 六边形
            'markersize': 5,
            'markevery': 5,
            'zorder': 5
        },

        # === 组3: 张量多层方法 (虚线) ===
        'multilayer_pagerank': {
            'color': '#1B9E77',  # 青绿色
            'linestyle': '--',  # 虚线
            'linewidth': 2.5,
            'marker': 'o',
            'markersize': 6,
            'markevery': 5,
            'zorder': 7
        },
        'multilayer_eigenvector': {
            'color': '#D95F02',  # 深橙色
            'linestyle': '--',  # 虚线
            'linewidth': 2.5,
            'marker': 's',
            'markersize': 6,
            'markevery': 5,
            'zorder': 7
        },
        # 'multilayer_betweenness': {
        #     'color': '#7570B3',  # 深紫色
        #     'linestyle': '--',  # 虚线
        #     'linewidth': 2.5,
        #     'marker': '^',
        #     'markersize': 6,
        #     'markevery': 5,
        #     'zorder': 7
        # },

        # === 组4: Coupled-PageRank (点划线) ===
        'coupled_pagerank': {
            'color': '#E7298A',  # 深粉色
            'linestyle': '-.',  # 点划线
            'linewidth': 2.5,
            'marker': 'D',
            'markersize': 6,
            'markevery': 5,
            'zorder': 8
        }
    }
    return style_config


def get_display_names():
    """获取显示名称映射"""
    display_names = {
        'multiheterorank': 'MultiHeteroRank ★',
        'degree_centrality': 'Degree',
        'weighted_degree_centrality': 'Weighted Degree',
        'pagerank': 'PageRank',
        'betweenness': 'Betweenness',
        'closeness': 'Closeness',
        'eigenvector_centrality': 'Eigenvector',
        'collective_influence': 'Collective Influence',
        'multilayer_pagerank': 'ML-PageRank',
        'multilayer_eigenvector': 'ML-Eigenvector',
        # 'multilayer_betweenness': 'ML-Betweenness',
        'coupled_pagerank': 'Coupled-PageRank'
    }
    return display_names


def get_plot_order():
    """获取绘制顺序（确保重要方法在上层）"""
    plot_order = [
        # 先绘制传统方法（底层）
        'collective_influence', 'closeness', 'eigenvector_centrality',
        'betweenness', 'pagerank', 'weighted_degree_centrality', 'degree_centrality',
        # 再绘制多层方法
        # 'multilayer_betweenness',
        'multilayer_eigenvector', 'multilayer_pagerank',
        'coupled_pagerank',
        # 最后绘制MultiHeteroRank（最上层）
        'multiheterorank'
    ]
    return plot_order


# ========================================================================
# 数据加载函数
# ========================================================================

def load_experiment_results(file_path):
    """
    加载实验结果数据

    Args:
        file_path: 文件路径（支持.json和.pkl格式）

    Returns:
        results_all: 完整的实验结果字典
    """
    if file_path.endswith('.pkl'):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    elif file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    else:
        raise ValueError(f"不支持的文件格式: {file_path}")


def find_data_file(data_dir, network_name, ratio, file_type='experiment_results'):
    """
    在目录中查找数据文件

    Args:
        data_dir: 数据目录
        network_name: 网络名称
        ratio: 比例
        file_type: 文件类型 ('experiment_results', 'centralities', 'strategies')

    Returns:
        file_path: 找到的文件路径
    """
    # 尝试不同的文件名模式
    patterns = [
        f'{network_name}_ratio{ratio:.2f}_{file_type}.json',
        f'{network_name}_ratio{ratio:.2f}_{file_type}.pkl',
        f'{network_name}_{file_type}.json',
        f'{network_name}_{file_type}.pkl',
    ]

    for pattern in patterns:
        file_path = os.path.join(data_dir, pattern)
        if os.path.exists(file_path):
            return file_path

    # 列出目录中所有文件帮助诊断
    if os.path.exists(data_dir):
        files = os.listdir(data_dir)
        logger.warning(f"未找到匹配的文件。目录 {data_dir} 中的文件:")
        for f in files:
            logger.warning(f"  - {f}")

    return None


# ========================================================================
# 绘图函数
# ========================================================================

def plot_single_network_separate(results_targeted, results_random, network_name,
                                 ratio, save_dir,
                                 style_config=None, display_names=None, plot_order=None,
                                 fig_format='pdf', dpi=300):
    """
    为单个网络绘制两个独立的图（targeted和random）
    使用颜色+线型+标记组合区分12种中心性方法

    Args:
        results_targeted: 目标攻击实验结果字典
        results_random: 随机失效实验结果字典
        network_name: 网络名称
        ratio: 保护/攻击比例
        save_dir: 保存目录
        style_config: 样式配置（可选，默认使用内置配置）
        display_names: 显示名称映射（可选）
        plot_order: 绘制顺序（可选）
        fig_format: 图片格式 ('pdf', 'png', 'svg', 'eps')
        dpi: 图片分辨率

    Returns:
        save_paths: 保存的文件路径列表
    """
    # 使用默认配置或自定义配置
    if style_config is None:
        style_config = get_style_config()
    if display_names is None:
        display_names = get_display_names()
    if plot_order is None:
        plot_order = get_plot_order()

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    save_paths = []

    # ========== 1. 绘制 Targeted Attack 图 ==========
    fig_targeted = plt.figure(figsize=(14, 9))
    ax = plt.gca()

    ax.set_title(f'{network_name} - Targeted Attack\n'
                 f'Protection/Attack Ratio: {ratio:.0%}',
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Fraction of removal node costs', fontsize=13)
    ax.set_ylabel('Normalized LMCC of residual network', fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, linestyle='--')

    for strategy_name in plot_order:
        if strategy_name in results_targeted and strategy_name in style_config:
            result = results_targeted[strategy_name]
            style = style_config[strategy_name]
            label = display_names.get(strategy_name, strategy_name)

            ax.plot(result['cost'], result['lmcc'],
                    label=label,
                    color=style['color'],
                    linestyle=style['linestyle'],
                    linewidth=style['linewidth'],
                    marker=style['marker'],
                    markersize=style['markersize'],
                    markevery=style['markevery'],
                    zorder=style['zorder'])

    if results_targeted:
        max_cost = max([max(r['cost']) for r in results_targeted.values() if len(r['cost']) > 0])
        ax.set_xlim(0, max_cost)

    # 分组图例
    ax.legend(loc='lower left', fontsize=9, framealpha=0.95, ncol=2,
              title='Methods (━ Single-layer, ┅ Multi-layer)', title_fontsize=10)

    plt.tight_layout()

    save_path_targeted = os.path.join(save_dir, f'{network_name}_targeted_ratio{ratio:.2f}_styled.{fig_format}')
    plt.savefig(save_path_targeted, format=fig_format, dpi=dpi, bbox_inches='tight')
    logger.info(f"目标攻击图已保存: {save_path_targeted}")
    save_paths.append(save_path_targeted)
    plt.close()

    # ========== 2. 绘制 Random Failure 图 ==========
    fig_random = plt.figure(figsize=(14, 9))
    ax = plt.gca()

    ax.set_title(f'{network_name} - Random Failure\n'
                 f'Protection/Attack Ratio: {ratio:.0%}',
                 fontsize=16, fontweight='bold')
    ax.set_xlabel('Fraction of removal node costs', fontsize=13)
    ax.set_ylabel('Normalized LMCC of residual network', fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, linestyle='--')

    for strategy_name in plot_order:
        if strategy_name in results_random and strategy_name in style_config:
            result = results_random[strategy_name]
            style = style_config[strategy_name]
            label = display_names.get(strategy_name, strategy_name)

            ax.plot(result['cost'], result['lmcc'],
                    label=label,
                    color=style['color'],
                    linestyle=style['linestyle'],
                    linewidth=style['linewidth'],
                    marker=style['marker'],
                    markersize=style['markersize'],
                    markevery=style['markevery'],
                    zorder=style['zorder'])

            # 添加误差带（如果有标准差数据）
            if 'lmcc_std' in result:
                lmcc_array = np.array(result['lmcc'])
                std_array = np.array(result['lmcc_std'])
                ax.fill_between(result['cost'],
                                lmcc_array - std_array,
                                lmcc_array + std_array,
                                color=style['color'],
                                alpha=0.15)

    if results_random:
        max_cost = max([max(r['cost']) for r in results_random.values() if len(r['cost']) > 0])
        ax.set_xlim(0, max_cost)

    ax.legend(loc='lower left', fontsize=9, framealpha=0.95, ncol=2,
              title='Methods (━ Single-layer, ┅ Multi-layer)', title_fontsize=10)

    plt.tight_layout()

    save_path_random = os.path.join(save_dir, f'{network_name}_random_ratio{ratio:.2f}_styled.{fig_format}')
    plt.savefig(save_path_random, format=fig_format, dpi=dpi, bbox_inches='tight')
    logger.info(f"随机失效图已保存: {save_path_random}")
    save_paths.append(save_path_random)
    plt.close()

    return save_paths


def plot_audc_comparison(data_dir, network_names, ratio, save_dir, fig_format='pdf'):
    """
    绘制多个网络的AUDC对比条形图

    Args:
        data_dir: 数据目录
        network_names: 网络名称列表
        ratio: 比例
        save_dir: 保存目录
        fig_format: 图片格式
    """
    display_names = get_display_names()
    style_config = get_style_config()

    all_audc_targeted = {}
    all_audc_random = {}

    for network_name in network_names:
        file_path = find_data_file(data_dir, network_name, ratio, 'experiment_results')
        if file_path is None:
            logger.warning(f"未找到网络 {network_name} 的数据文件")
            continue

        results = load_experiment_results(file_path)

        all_audc_targeted[network_name] = {
            strategy: result['audc']
            for strategy, result in results.get('targeted', {}).items()
        }
        all_audc_random[network_name] = {
            strategy: result['audc']
            for strategy, result in results.get('random', {}).items()
        }

    if not all_audc_targeted:
        logger.error("没有加载到任何数据")
        return

    # 获取所有策略名称
    all_strategies = set()
    for audc_dict in all_audc_targeted.values():
        all_strategies.update(audc_dict.keys())
    strategies = sorted(all_strategies)

    # 创建条形图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    x = np.arange(len(strategies))
    width = 0.8 / len(network_names)

    # 目标攻击AUDC
    ax1 = axes[0]
    for i, network_name in enumerate(network_names):
        audc_values = [all_audc_targeted.get(network_name, {}).get(s, 0) for s in strategies]
        ax1.bar(x + i * width, audc_values, width, label=network_name, alpha=0.8)

    ax1.set_xlabel('Strategy')
    ax1.set_ylabel('AUDC')
    ax1.set_title(f'Targeted Attack - AUDC Comparison (ratio={ratio:.0%})')
    ax1.set_xticks(x + width * (len(network_names) - 1) / 2)
    ax1.set_xticklabels([display_names.get(s, s) for s in strategies], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # 随机失效AUDC
    ax2 = axes[1]
    for i, network_name in enumerate(network_names):
        audc_values = [all_audc_random.get(network_name, {}).get(s, 0) for s in strategies]
        ax2.bar(x + i * width, audc_values, width, label=network_name, alpha=0.8)

    ax2.set_xlabel('Strategy')
    ax2.set_ylabel('AUDC')
    ax2.set_title(f'Random Failure - AUDC Comparison (ratio={ratio:.0%})')
    ax2.set_xticks(x + width * (len(network_names) - 1) / 2)
    ax2.set_xticklabels([display_names.get(s, s) for s in strategies], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    save_path = os.path.join(save_dir, f'audc_comparison_ratio{ratio:.2f}.{fig_format}')
    plt.savefig(save_path, format=fig_format, dpi=300, bbox_inches='tight')
    logger.info(f"AUDC对比图已保存: {save_path}")
    plt.close()

    return save_path


def plot_from_data_file(data_file, save_dir, network_name=None, ratio=None,
                        fig_format='pdf', dpi=300):
    """
    从数据文件直接绘图

    Args:
        data_file: 实验结果数据文件路径
        save_dir: 保存目录
        network_name: 网络名称（如果为None，从元数据中读取）
        ratio: 比例（如果为None，从元数据中读取）
        fig_format: 图片格式
        dpi: 图片分辨率

    Returns:
        save_paths: 保存的文件路径列表
    """
    # 加载数据
    results = load_experiment_results(data_file)

    # 从元数据获取信息
    metadata = results.get('metadata', {})
    if network_name is None:
        network_name = metadata.get('network_name', 'Unknown')
    if ratio is None:
        ratio = metadata.get('ratio', 0.01)

    # 获取实验结果
    results_targeted = results.get('targeted', {})
    results_random = results.get('random', {})

    # 绘图
    save_paths = plot_single_network_separate(
        results_targeted, results_random,
        network_name, ratio, save_dir,
        fig_format=fig_format, dpi=dpi
    )

    return save_paths


def plot_selected_methods(results_targeted, results_random, network_name, ratio, save_dir,
                          selected_methods=None, fig_format='pdf'):
    """
    仅绘制选定的方法（用于生成简洁的对比图）

    Args:
        results_targeted: 目标攻击结果
        results_random: 随机失效结果
        network_name: 网络名称
        ratio: 比例
        save_dir: 保存目录
        selected_methods: 要绘制的方法列表（如果为None，绘制全部）
        fig_format: 图片格式
    """
    style_config = get_style_config()
    display_names = get_display_names()

    if selected_methods is None:
        selected_methods = list(results_targeted.keys())

    # 过滤只保留选定的方法
    filtered_targeted = {k: v for k, v in results_targeted.items() if k in selected_methods}
    filtered_random = {k: v for k, v in results_random.items() if k in selected_methods}

    # 绘图
    save_paths = plot_single_network_separate(
        filtered_targeted, filtered_random,
        network_name + '_selected', ratio, save_dir,
        style_config=style_config, display_names=display_names,
        plot_order=selected_methods,
        fig_format=fig_format
    )

    return save_paths


# ========================================================================
# 命令行接口
# ========================================================================

def main():
    """命令行入口函数"""
    parser = argparse.ArgumentParser(description='从保存的数据文件生成图形')
    parser.add_argument('--data_dir', type=str, required=True, help='数据文件目录')
    parser.add_argument('--network', type=str, help='网络名称')
    parser.add_argument('--ratio', type=float, default=0.01, help='保护/攻击比例')
    parser.add_argument('--output_dir', type=str, help='输出目录（默认与数据目录相同）')
    parser.add_argument('--format', type=str, default='pdf', choices=['pdf', 'png', 'svg', 'eps'],
                        help='图片格式')
    parser.add_argument('--dpi', type=int, default=300, help='图片分辨率')
    parser.add_argument('--data_file', type=str, help='直接指定数据文件路径')

    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir else args.data_dir

    if args.data_file:
        # 直接从指定文件绘图
        plot_from_data_file(
            args.data_file, output_dir,
            network_name=args.network, ratio=args.ratio,
            fig_format=args.format, dpi=args.dpi
        )
    elif args.network:
        # 从目录中查找文件并绘图
        data_file = find_data_file(args.data_dir, args.network, args.ratio, 'experiment_results')
        if data_file:
            plot_from_data_file(
                data_file, output_dir,
                network_name=args.network, ratio=args.ratio,
                fig_format=args.format, dpi=args.dpi
            )
        else:
            logger.error(f"未找到网络 {args.network} 的数据文件")
    else:
        # 列出目录中所有可用的数据文件
        logger.info(f"目录 {args.data_dir} 中的数据文件:")
        if os.path.exists(args.data_dir):
            for f in os.listdir(args.data_dir):
                if 'experiment_results' in f:
                    logger.info(f"  - {f}")
        logger.info("请使用 --network 参数指定网络名称，或使用 --data_file 直接指定文件")


# ========================================================================
# 示例：如何修改样式并重新绘图
# ========================================================================

def example_custom_style_plot(data_file, save_dir):
    """
    示例：使用自定义样式重新绘图

    可以复制此函数并修改样式配置来生成不同风格的图形
    """
    # 加载数据
    results = load_experiment_results(data_file)

    # 自定义样式配置
    custom_style = {
        'multiheterorank': {
            'color': 'red',
            'linestyle': '-',
            'linewidth': 4.0,
            'marker': '*',
            'markersize': 12,
            'markevery': 3,
            'zorder': 10
        },
        'pagerank': {
            'color': 'blue',
            'linestyle': '--',
            'linewidth': 2.0,
            'marker': 'o',
            'markersize': 6,
            'markevery': 5,
            'zorder': 5
        },
        # 添加更多自定义样式...
    }

    # 自定义显示名称
    custom_names = {
        'multiheterorank': 'Our Method (MultiHeteroRank)',
        'pagerank': 'PageRank Baseline',
        # 添加更多...
    }

    # 绘图
    metadata = results.get('metadata', {})
    plot_single_network_separate(
        results.get('targeted', {}),
        results.get('random', {}),
        metadata.get('network_name', 'Network'),
        metadata.get('ratio', 0.01),
        save_dir,
        style_config=custom_style,
        display_names=custom_names,
        plot_order=['multiheterorank', 'pagerank']  # 只绘制选定的方法
    )


if __name__ == "__main__":
    # 如果直接运行此脚本，使用命令行接口
    # 也可以注释掉下面这行，直接在这里配置参数进行绘图
    # main()

    # 或者直接在这里配置参数：
    data_dir = "E:/traderank/钴产业链/结果3/robustness_results_with_tensor_2N_sparse"
    network_name = "S.pombe"
    ratio = 0.01

    data_file = find_data_file(data_dir, network_name, ratio, 'experiment_results')
    if data_file:
        plot_from_data_file(data_file, data_dir, network_name, ratio)