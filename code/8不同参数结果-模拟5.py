"""
修改版:使用单节点逐步移除的多层网络DomiRank系统性异质性组合实验
========================================================
主要修改:
1. [SINGLE_NODE] 每次移除1个节点,而非按比例批量移除
2. [RECORD_EACH_STEP] 每移除一个节点记录一次LMCC和cost
3. [COST_CUMULATIVE] 基于节点度数的累积成本计算
4. [COMPATIBLE_OUTPUT] 兼容代码2和代码3的输出格式
5. [DOMIRANK_DIRECT] ⭐ DomiRank采用3N维向量直接排序,不取平均
========================================================
"""
import sys

sys.path.append('D:/pythoncode/hererorank/单进程domirank//')
import domirank as dr
import networkx as nx
import numpy as np
import pandas as pd
import random
from collections import defaultdict
import itertools
from scipy import stats
import multiprocessing as mp
from functools import partial
import time
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import pickle
import hashlib
from tqdm import tqdm, trange
import warnings
import sqlite3
import os
from pathlib import Path
import glob
import logging
import traceback

warnings.filterwarnings('ignore')

# 配置日志系统
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('D:/traderank/钴产业链/gmm_experiment_single_node2.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ════════════════ 集成代码1的GMM网络生成器类 ══════════════════

class ThreeLayerHeterogeneousNetwork:
    def __init__(self):
        # 节点规模配置
        self.node_configs = {
            'NH1_同质规模': (100, 100, 100),
            'NH2_递增规模': (50, 100, 200),
            'NH3_递减规模': (200, 100, 50),
            'NH4_中间层大': (50, 200, 50),
            'NH5_两端大': (200, 50, 200)
        }

        # 权重配置
        self.weight_configs = {
            'WH1_同质权重': {
                '第一层': {'min': 1.0, 'max': 100.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 1.0, 'max': 100.0}
            },
            'WH2_递增权重': {
                '第一层': {'min': 0.1, 'max': 10.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 10.0, 'max': 1000.0}
            },
            'WH3_递减权重': {
                '第一层': {'min': 10.0, 'max': 1000.0},
                '第二层': {'min': 1.0, 'max': 100.0},
                '第三层': {'min': 0.1, 'max': 10.0}
            },
            'WH4_中间高权重': {
                '第一层': {'min': 0.1, 'max': 10.0},
                '第二层': {'min': 10.0, 'max': 1000.0},
                '第三层': {'min': 0.1, 'max': 10.0}
            },
            'WH5_两端高权重': {
                '第一层': {'min': 10.0, 'max': 1000.0},
                '第二层': {'min': 0.1, 'max': 10.0},
                '第三层': {'min': 10.0, 'max': 1000.0}
            }
        }

        # 网络拓扑参数配置
        self.topology_configs = {
            'TH1_同质拓扑': {
                '第一层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第二层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4},
                '第三层': {'gamma': 2.5, 'kbar': 6.0, 'T': 0.4}
            },
            'TH2_递增度分布': {
                '第一层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第二层': {'gamma': 2.5, 'kbar': 8.0, 'T': 0.4},
                '第三层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5}
            },
            'TH3_递减度分布': {
                '第一层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5},
                '第二层': {'gamma': 2.5, 'kbar': 8.0, 'T': 0.4},
                '第三层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3}
            },
            'TH4_中间层高度': {
                '第一层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第二层': {'gamma': 2.0, 'kbar': 15.0, 'T': 0.6},
                '第三层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3}
            },
            'TH5_两端高度': {
                '第一层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5},
                '第二层': {'gamma': 3.0, 'kbar': 4.0, 'T': 0.3},
                '第三层': {'gamma': 2.0, 'kbar': 12.0, 'T': 0.5}
            }
        }

    def calculate_kmin(self, kbar, gamma):
        return (kbar * (gamma - 2.0) / (gamma - 1))

    def calculate_c(self, kbar, T, gamma):
        return (kbar * np.sin(T * np.pi) / (2.0 * T) * np.power(((gamma - 2.0) / (gamma - 1.0)), 2.0))

    def calculate_r(self, N, C):
        return (2.0 * np.log(N / C))

    def sample_kappa(self, N, kmin, gamma):
        kappa = []
        for i in range(N):
            kappa.append(kmin * np.power(1.0 - np.random.random(), 1.0 / (1.0 - gamma)))
        return np.array(kappa)

    def sample_theta(self, N):
        theta = []
        for i in range(N):
            theta.append(2.0 * np.pi * np.random.random())
        return np.array(theta)

    def create_layer_network(self, kappa, theta, T, kbar):
        N = len(kappa)
        twoPI = 2 * np.pi
        links = []
        invT = 1.0 / T

        for i in range(N - 1):
            for j in range(i + 1, N):
                dTheta = N / (twoPI) * np.abs(np.pi - np.abs(np.pi - np.abs(theta[i] - theta[j])))
                mu = np.sin(T * np.pi) / (twoPI * T * kbar)
                r = dTheta / (mu * kappa[i] * kappa[j])
                if np.random.random() < (1.0 / (1.0 + np.power(r, invT))):
                    links.append((i, j))

        return links

    def generate_power_law_weights(self, edges, min_weight, max_weight, alpha=2.0):
        weights = {}
        for edge in edges:
            u = np.random.random()
            weight = min_weight * np.power(max_weight / min_weight, u)
            weights[edge] = weight
            weights[(edge[1], edge[0])] = weight
        return weights

    def create_three_layer_network(self, node_config_name, weight_config_name, topology_config_name):
        nodes = self.node_configs[node_config_name]
        weight_config = self.weight_configs[weight_config_name]
        topology_config = self.topology_configs[topology_config_name]

        N1, N2, N3 = nodes
        max_nodes = max(nodes)

        networks = {'layers': [], 'edge_weights': [], 'node_mappings': []}

        layer_names = ['第一层', '第二层', '第三层']
        layer_nodes = [N1, N2, N3]

        for layer_idx, (layer_name, N) in enumerate(zip(layer_names, layer_nodes)):
            topo_params = topology_config[layer_name]
            gamma = topo_params['gamma']
            kbar = topo_params['kbar']
            T = topo_params['T']

            kmin = self.calculate_kmin(kbar, gamma)
            C = self.calculate_c(kbar, T, gamma)
            R = self.calculate_r(N, C)

            kappa = self.sample_kappa(N, kmin, gamma)
            theta = self.sample_theta(N)

            links = self.create_layer_network(kappa, theta, T, kbar)

            G = nx.Graph()
            G.add_nodes_from(range(N))
            G.add_edges_from(links)

            weight_params = weight_config[layer_name]
            edge_weights = self.generate_power_law_weights(
                links, weight_params['min'], weight_params['max']
            )

            for edge, weight in edge_weights.items():
                if G.has_edge(edge[0], edge[1]):
                    G.edges[edge[0], edge[1]]['weight'] = weight

            networks['layers'].append(G)
            networks['edge_weights'].append(edge_weights)

            node_mapping = {i: i + layer_idx * max_nodes for i in range(N)}
            networks['node_mappings'].append(node_mapping)

        return networks


# ════════════════ 异质性模式定义 ══════════════════

layer_names = ['第一层', '第二层', '第三层']

node_heterogeneity_patterns = {
    'NH1_同质规模': 'NH1_同质规模',
    'NH2_递增规模': 'NH2_递增规模',
    'NH3_递减规模': 'NH3_递减规模',
    'NH4_中间层大': 'NH4_中间层大',
    'NH5_两端大': 'NH5_两端大'
}

weight_heterogeneity_patterns = {
    'WH1_同质权重': 'WH1_同质权重',
    'WH2_递增权重': 'WH2_递增权重',
    'WH3_递减权重': 'WH3_递减权重',
    'WH4_中间高权重': 'WH4_中间高权重',
    'WH5_两端高权重': 'WH5_两端高权重'
}

degree_heterogeneity_patterns = {
    'DH1_同质拓扑': 'TH1_同质拓扑',
    'DH2_递增异质性': 'TH2_递增度分布',
    'DH3_递减异质性': 'TH3_递减度分布',
    'DH4_中间高异质性': 'TH4_中间层高度',
    'DH5_两端高异质性': 'TH5_两端高度'
}

# ════════════════ 实验参数 ══════════════════
directed_opts = [True]
omega_list = [0.2, 0.4, 0.6, 0.8, 1.0]
FIXED_ALPHA = 0.01

# 批次处理参数
n_repeats_per_batch = 4
total_repeats = 100
total_batches = total_repeats // n_repeats_per_batch

# 并行处理参数
NUM_PROCESSES = max(1, mp.cpu_count() - 3)
BATCH_SIZE = 2

# 【关键修改】每次移除1个节点
SINGLE_NODE_REMOVAL = True

# 输出路径配置
OUTPUT_BASE_PATH = 'D:/traderank/钴产业链/gmm_attack_results_single_node2/'


# ════════════════ 中心性计算函数 ══════════════════

def calculate_collective_influence(G, l=2):
    """计算集体影响力(Collective Influence, CI)中心性"""
    ci_values = {}

    try:
        if G.is_directed():
            G_undirected = G.to_undirected()
        else:
            G_undirected = G

        for node in G.nodes():
            k_i = G_undirected.degree(node)

            if k_i <= 1:
                ci_values[node] = 0.0
                continue

            try:
                distances = nx.single_source_shortest_path_length(G_undirected, node, cutoff=l)
                nodes_at_distance_l = [n for n, d in distances.items() if d == l]
                sum_kj_minus_1 = sum(G_undirected.degree(j) - 1 for j in nodes_at_distance_l)
                ci_values[node] = (k_i - 1) * sum_kj_minus_1

            except:
                ci_values[node] = 0.0

        return ci_values

    except Exception as e:
        logger.warning(f"CI计算失败: {e}")
        return {node: 0.0 for node in G.nodes()}


def calculate_weighted_degree_centrality(G):
    """计算加权度中心性 (Weighted Degree Centrality)"""
    weighted_degree = {}

    try:
        if G.is_directed():
            G_undirected = G.to_undirected()
        else:
            G_undirected = G

        for node in G_undirected.nodes():
            total_weight = 0.0
            for neighbor in G_undirected.neighbors(node):
                edge_data = G_undirected.get_edge_data(node, neighbor)
                weight = edge_data.get('weight', 1.0) if edge_data else 1.0
                total_weight += weight

            weighted_degree[node] = total_weight

        return weighted_degree

    except Exception as e:
        logger.warning(f"加权度中心性计算失败: {e}")
        return {node: 0.0 for node in G.nodes()}


# ════════════════ 工具函数 ══════════════════

def generate_complete_125_combinations():
    """生成完整的125种组合(5×5×5)"""

    nh_patterns = list(node_heterogeneity_patterns.keys())
    wh_patterns = list(weight_heterogeneity_patterns.keys())
    dh_patterns = list(degree_heterogeneity_patterns.keys())

    assert len(nh_patterns) == 5
    assert len(wh_patterns) == 5
    assert len(dh_patterns) == 5

    combinations = []

    for nh, wh, dh in itertools.product(nh_patterns, wh_patterns, dh_patterns):
        is_nh_homo = (nh == 'NH1_同质规模')
        is_wh_homo = (wh == 'WH1_同质权重')
        is_dh_homo = (dh == 'DH1_同质拓扑')

        hetero_count = sum([not is_nh_homo, not is_wh_homo, not is_dh_homo])

        if hetero_count == 0:
            experiment_type, active_heterogeneity = '全同质基线', 'All_Homogeneous'
        elif hetero_count == 1:
            if not is_nh_homo:
                experiment_type, active_heterogeneity = '单独异质性', 'Node'
            elif not is_wh_homo:
                experiment_type, active_heterogeneity = '单独异质性', 'Weight'
            else:
                experiment_type, active_heterogeneity = '单独异质性', 'Degree'
        elif hetero_count == 2:
            if is_nh_homo:
                experiment_type, active_heterogeneity = '两两组合', 'Weight+Degree'
            elif is_wh_homo:
                experiment_type, active_heterogeneity = '两两组合', 'Node+Degree'
            else:
                experiment_type, active_heterogeneity = '两两组合', 'Node+Weight'
        elif hetero_count == 3:
            experiment_type, active_heterogeneity = '三重组合', 'Node+Weight+Degree'
        else:
            experiment_type, active_heterogeneity = '未知', 'Unknown'

        combinations.append({
            'experiment_type': experiment_type,
            'active_heterogeneity': active_heterogeneity,
            'nh_pattern': nh,
            'wh_pattern': wh,
            'dh_pattern': dh
        })

    assert len(combinations) == 125
    logger.info(f"[SUCCESS] 成功生成125种异质性组合")
    return combinations


def normalize(s: pd.Series):
    return (s - s.min()) / (s.max() - s.min()) if s.max() != s.min() else s * 0


def generate_multilayer_network_gmm_optimized(combination, seed=None):
    """使用GMM生成器的优化版多层网络生成"""

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    generator = ThreeLayerHeterogeneousNetwork()

    nh_pattern = node_heterogeneity_patterns[combination['nh_pattern']]
    wh_pattern = weight_heterogeneity_patterns[combination['wh_pattern']]
    dh_pattern = degree_heterogeneity_patterns[combination['dh_pattern']]

    try:
        network_data = generator.create_three_layer_network(nh_pattern, wh_pattern, dh_pattern)
        layers = network_data['layers']

        nets = {}
        N_list = []

        for i, layer_name in enumerate(layer_names):
            if i < len(layers):
                G_undirected = layers[i]
                N_list.append(G_undirected.number_of_nodes())

                G = nx.DiGraph()
                G.add_nodes_from(G_undirected.nodes())

                for u, v, data in G_undirected.edges(data=True):
                    weight = data.get('weight', 1.0)
                    G.add_edge(u, v, weight=weight)
                    G.add_edge(v, u, weight=weight)

                nets[layer_name] = G
            else:
                G = nx.DiGraph()
                G.add_nodes_from(range(10))
                nets[layer_name] = G
                N_list.append(10)

        return nets, N_list

    except Exception as e:
        logger.error(f"GMM网络生成失败: {e}")
        nets = {}
        N_list = [50, 50, 50]

        for i, layer_name in enumerate(layer_names):
            G = nx.DiGraph()
            n_nodes = N_list[i]
            G.add_nodes_from(range(n_nodes))

            for _ in range(n_nodes * 2):
                u, v = random.sample(range(n_nodes), 2)
                G.add_edge(u, v, weight=random.uniform(0.1, 100.0))

            nets[layer_name] = G

        return nets, N_list


def merge_multilayer_networks(layers_dict):
    """合并多层网络为单层网络"""
    try:
        all_nodes = set()
        for G in layers_dict.values():
            all_nodes.update(G.nodes())

        merged_graph = nx.DiGraph()
        merged_graph.add_nodes_from(all_nodes)

        edge_weights = {}
        for G in layers_dict.values():
            for u, v, data in G.edges(data=True):
                edge = (u, v)
                weight = data.get('weight', 1.0)
                edge_weights[edge] = edge_weights.get(edge, 0) + weight

        for (u, v), total_weight in edge_weights.items():
            merged_graph.add_edge(u, v, weight=total_weight)

        return merged_graph

    except Exception as e:
        logger.error(f"网络合并失败: {e}")
        return nx.DiGraph()


def compute_merged_network_centralities(layers_dict, omega_val):
    """
    计算合并网络的各种中心性指标(固定alpha=0.01)
    ⭐ 修改版: DomiRank采用3N维向量直接排序,不取平均
    """
    try:
        alpha_val = FIXED_ALPHA

        # 1. 计算多层DomiRank
        adjacency_matrices = []
        node_mappings = {}

        for layer_name in layer_names:
            if layer_name in layers_dict:
                G = layers_dict[layer_name]
                nodes = list(G.nodes())
                mapping = {node: i for i, node in enumerate(nodes)}
                reverse_mapping = {i: node for i, node in enumerate(nodes)}

                G_relabeled = nx.relabel_nodes(G, mapping)
                adj_matrix = nx.to_numpy_array(G_relabeled, weight='weight', dtype=np.float64)

                adjacency_matrices.append(adj_matrix)
                node_mappings[layer_name] = {
                    'mapping': mapping,
                    'reverse_mapping': reverse_mapping,
                    'nodes': nodes
                }

        # 2. 多层DomiRank计算
        success, multilayer_centrality = dr.multilayer_domirank_simplified(
            adjacency_matrices,
            omega_12=omega_val,
            omega_23=omega_val,
            omega_13=omega_val,
            analytical=True
        )

        if not success:
            multilayer_centrality = np.zeros(sum(adj.shape[0] for adj in adjacency_matrices))

        # 3. 合并网络
        merged_graph = merge_multilayer_networks(layers_dict)

        # 4. 计算各种中心性指标
        centrality_results = {}

        try:
            centrality_results['degree_centrality'] = nx.degree_centrality(merged_graph)
        except:
            centrality_results['degree_centrality'] = {n: 0.0 for n in merged_graph.nodes()}

        try:
            centrality_results['pagerank'] = nx.pagerank(merged_graph, weight='weight')
        except:
            n_nodes = len(merged_graph.nodes())
            centrality_results['pagerank'] = {n: 1.0 / n_nodes for n in merged_graph.nodes()}

        try:
            centrality_results['betweenness'] = nx.betweenness_centrality(merged_graph, weight='weight')
        except:
            centrality_results['betweenness'] = {n: 0.0 for n in merged_graph.nodes()}

        try:
            centrality_results['closeness'] = nx.closeness_centrality(merged_graph)
        except:
            centrality_results['closeness'] = {n: 0.0 for n in merged_graph.nodes()}

        try:
            centrality_results['collective_influence'] = calculate_collective_influence(merged_graph, l=2)
        except Exception as e:
            logger.warning(f"CI计算失败: {e}")
            centrality_results['collective_influence'] = {n: 0.0 for n in merged_graph.nodes()}

        try:
            centrality_results['eigenvector'] = nx.eigenvector_centrality(
                merged_graph,
                max_iter=1000,
                tol=1e-6,
                weight='weight'
            )
        except Exception as e:
            logger.warning(f"特征向量中心性计算失败: {e}")
            centrality_results['eigenvector'] = {n: 0.0 for n in merged_graph.nodes()}

        try:
            centrality_results['weighted_degree_centrality'] = calculate_weighted_degree_centrality(merged_graph)
        except Exception as e:
            logger.warning(f"加权度中心性计算失败: {e}")
            centrality_results['weighted_degree_centrality'] = {n: 0.0 for n in merged_graph.nodes()}

        # ⭐⭐⭐ 5. 【关键修改】保存完整的3N维DomiRank向量和映射信息
        centrality_results['multilayer_domirank_vector'] = multilayer_centrality
        centrality_results['multilayer_domirank_node_mappings'] = node_mappings
        centrality_results['multilayer_domirank_layer_sizes'] = [adj.shape[0] for adj in adjacency_matrices]

        # 为兼容性创建一个dummy字典(实际排序时不使用)
        centrality_results['multilayer_domirank'] = {n: 0.0 for n in merged_graph.nodes()}

        return centrality_results

    except Exception as e:
        logger.error(f"中心性计算失败: {e}")
        return {}


def create_domirank_attack_order_from_vector(centrality_results):
    """
    ⭐ 从3N维DomiRank向量直接创建攻击顺序

    Parameters:
    -----------
    centrality_results : dict
        包含multilayer_domirank_vector等信息的字典

    Returns:
    --------
    attack_order : list
        按DomiRank值降序排列的节点列表
    """
    try:
        multilayer_centrality = centrality_results['multilayer_domirank_vector']
        node_mappings = centrality_results['multilayer_domirank_node_mappings']
        layer_sizes = centrality_results['multilayer_domirank_layer_sizes']

        # 创建(位置索引, 中心性值, 原始节点ID, 层名)的列表
        position_data = []

        start_idx = 0
        for layer_idx, layer_name in enumerate(layer_names):
            if layer_name in node_mappings:
                layer_size = layer_sizes[layer_idx]
                layer_centrality = multilayer_centrality[start_idx:start_idx + layer_size]
                reverse_mapping = node_mappings[layer_name]['reverse_mapping']

                for j in range(len(layer_centrality)):
                    if j in reverse_mapping:
                        original_node = reverse_mapping[j]
                        centrality_value = float(layer_centrality[j])

                        position_data.append({
                            'position': start_idx + j,
                            'centrality': centrality_value,
                            'node_id': original_node,
                            'layer': layer_name
                        })

                start_idx += layer_size

        # 按中心性值降序排序
        position_data.sort(key=lambda x: (-x['centrality'], x['position']))

        # 提取排序后的节点序列(去重)
        attack_order = []
        seen_nodes = set()

        for data in position_data:
            node_id = data['node_id']
            if node_id not in seen_nodes:
                attack_order.append(node_id)
                seen_nodes.add(node_id)

        logger.info(f"    从3N维向量生成DomiRank攻击序列: {len(attack_order)}个唯一节点")

        return attack_order

    except Exception as e:
        logger.error(f"从DomiRank向量创建攻击序列失败: {e}")
        return []


def get_merged_network_component_size(merged_graph):
    """计算最大连通分量大小"""
    try:
        if len(merged_graph.nodes()) == 0:
            return 0
        undirected_graph = merged_graph.to_undirected()
        connected_components = list(nx.connected_components(undirected_graph))
        return max(len(c) for c in connected_components) if connected_components else 0
    except:
        return 0


def single_node_attack(layers_dict, centrality_results):
    """
    【关键修改】单节点逐步攻击分析
    ⭐ DomiRank使用3N维向量直接排序
    """

    attack_results = {}
    centrality_metrics = ['multilayer_domirank', 'degree_centrality', 'pagerank',
                          'betweenness', 'closeness', 'collective_influence',
                          'eigenvector', 'weighted_degree_centrality']

    # 获取节点度数作为成本
    merged_graph = merge_multilayer_networks(layers_dict)
    node_costs = {node: merged_graph.degree(node) for node in merged_graph.nodes()}
    total_cost = sum(node_costs.values())

    for metric in centrality_metrics:
        try:
            if metric not in centrality_results or not centrality_results[metric]:
                continue

            # ⭐⭐⭐ 【关键】DomiRank特殊处理:使用3N维向量直接排序
            if metric == 'multilayer_domirank' and 'multilayer_domirank_vector' in centrality_results:
                logger.info(f"  使用3N维向量直接排序DomiRank攻击序列")
                attack_order = create_domirank_attack_order_from_vector(centrality_results)

                if not attack_order:
                    logger.warning(f"  DomiRank攻击序列为空,跳过")
                    continue
            else:
                # 其他指标:按中心性排序
                attack_order = sorted(centrality_results[metric].items(),
                                      key=lambda x: (-x[1], x[0]))
                attack_order = [node for node, _ in attack_order]

            current_layers = {name: G.copy() for name, G in layers_dict.items()}
            initial_lmcc = get_merged_network_component_size(merge_multilayer_networks(current_layers))

            if initial_lmcc == 0:
                initial_lmcc = 1

            lmcc_evolution = []
            cost_evolution = []
            cumulative_cost = 0.0

            # 记录初始状态
            lmcc_evolution.append(1.0)
            cost_evolution.append(0.0)

            # 【关键】每次移除1个节点
            for node_to_remove in attack_order:
                # 累积成本
                cumulative_cost += node_costs.get(node_to_remove, 0)

                # 从各层移除节点
                for layer_name in current_layers:
                    if current_layers[layer_name].has_node(node_to_remove):
                        current_layers[layer_name].remove_node(node_to_remove)

                # 记录当前LMCC和成本
                current_merged = merge_multilayer_networks(current_layers)
                current_lmcc = get_merged_network_component_size(current_merged)
                lmcc_evolution.append(current_lmcc / initial_lmcc)
                cost_evolution.append(cumulative_cost / total_cost if total_cost > 0 else 0)

            # 计算AUDC
            audc = np.trapz(lmcc_evolution, cost_evolution) if len(lmcc_evolution) > 1 else 0.0

            attack_results[metric] = {
                'lmcc_evolution': lmcc_evolution,
                'cost_evolution': cost_evolution,
                'audc': audc
            }

        except Exception as e:
            logger.warning(f"攻击分析失败 {metric}: {e}")

    return attack_results


def save_attack_results_for_plotting(combination, rep, omega_val, attack_results, output_path):
    """保存攻击结果为绘图格式,参考代码3的输出格式"""
    import os

    combo_name = f"{combination['nh_pattern']}_{combination['wh_pattern']}_{combination['dh_pattern']}"
    result_dir = f"{output_path}{combo_name}_rep{rep}/"
    os.makedirs(result_dir, exist_ok=True)

    for metric, data in attack_results.items():
        # 保存cost文件
        cost_file = f"{result_dir}cost_{metric}_omega{omega_val:.1f}.txt"
        with open(cost_file, 'w') as f:
            for cost in data['cost_evolution']:
                f.write(f"{cost:.10f}\n")

        # 保存MaxCCList文件
        lmcc_file = f"{result_dir}MaxCCList_{metric}_omega{omega_val:.1f}.txt"
        with open(lmcc_file, 'w') as f:
            for lmcc in data['lmcc_evolution']:
                f.write(f"{lmcc:.10f}\n")


def extract_heterogeneity_params(combination):
    """提取异质性参数用于记录"""
    generator = ThreeLayerHeterogeneousNetwork()

    nh_pattern = node_heterogeneity_patterns[combination['nh_pattern']]
    N_list = generator.node_configs[nh_pattern]

    wh_pattern = weight_heterogeneity_patterns[combination['wh_pattern']]
    wh_config = generator.weight_configs[wh_pattern]

    dh_pattern = degree_heterogeneity_patterns[combination['dh_pattern']]
    dh_config = generator.topology_configs[dh_pattern]

    weight_summary = {}
    for layer in layer_names:
        config = wh_config[layer]
        weight_summary[f'{layer}_权重范围'] = f"[{config['min']}-{config['max']}]"

    topo_summary = {}
    for layer in layer_names:
        config = dh_config[layer]
        topo_summary[f'{layer}_gamma值'] = config['gamma']
        topo_summary[f'{layer}_kbar值'] = config['kbar']
        topo_summary[f'{layer}_T值'] = config['T']

    return {
        '节点数配置': str(N_list),
        **weight_summary,
        **topo_summary
    }


# ════════════════ 主实验函数 ══════════════════

def process_single_experiment_single_node(args):
    """单节点移除版实验处理函数"""
    combination, rep, directed, process_id = args

    base_seed = 42 + process_id * 1000 + rep
    random.seed(base_seed)
    np.random.seed(base_seed)

    records = []
    errors = []

    try:
        hetero_params = extract_heterogeneity_params(combination)

        # 1. 网络生成阶段
        try:
            nets, N_list = generate_multilayer_network_gmm_optimized(combination, base_seed)
        except Exception as e:
            error_msg = f"GMM网络生成失败: {e}"
            errors.append(error_msg)
            return []

        # 2. 中心性计算和攻击分析(单节点移除)
        try:
            for omega in omega_list:
                try:
                    # 计算中心性(固定alpha)
                    centrality_results = compute_merged_network_centralities(nets, omega)

                    # 执行单节点攻击分析
                    attack_results = single_node_attack(nets, centrality_results)

                    # 保存绘图数据
                    save_attack_results_for_plotting(
                        combination, rep, omega, attack_results, OUTPUT_BASE_PATH
                    )

                    # 记录统计结果
                    for metric, attack_data in attack_results.items():
                        try:
                            records.append({
                                'repeat': rep,
                                '组合类型': combination['experiment_type'],
                                '活跃异质性': combination['active_heterogeneity'],
                                'nh_pattern': combination['nh_pattern'],
                                'wh_pattern': combination['wh_pattern'],
                                'dh_pattern': combination['dh_pattern'],
                                **hetero_params,
                                '是否有向': directed,
                                '中心性指标': metric,
                                'omega': omega,
                                'removal_mode': 'single_node',
                                'AUDC': attack_data['audc'],
                                'initial_lmcc': attack_data['lmcc_evolution'][0] if attack_data[
                                    'lmcc_evolution'] else 0.0,
                                'final_lmcc': attack_data['lmcc_evolution'][-1] if attack_data[
                                    'lmcc_evolution'] else 0.0,
                                'lmcc_decline_rate': (attack_data['lmcc_evolution'][0] - attack_data['lmcc_evolution'][
                                    -1]) if len(attack_data['lmcc_evolution']) >= 2 else 0.0,
                                'total_steps': len(attack_data['lmcc_evolution']) - 1,
                            })

                        except Exception as e:
                            error_msg = f"记录生成失败 {metric}: {e}"
                            errors.append(error_msg)

                except Exception as e:
                    error_msg = f"中心性/攻击分析失败 omega={omega}: {e}"
                    errors.append(error_msg)

        except Exception as e:
            error_msg = f"多层分析整体失败: {e}"
            errors.append(error_msg)

        del nets
        gc.collect()

        return records

    except Exception as e:
        error_msg = f"实验处理意外失败: {e}"
        logger.error(
            f"组合{combination['nh_pattern']}_{combination['wh_pattern']}_{combination['dh_pattern']}: {error_msg}\n{traceback.format_exc()}")
        return []


# ════════════════ 批次管理 ══════════════════

class BatchManager:
    """批次实验管理器"""

    def __init__(self, base_path='D:/traderank/钴产业链/', total_batches=1):
        self.base_path = Path(base_path)
        self.total_batches = total_batches
        self.batch_results_dir = self.base_path / 'batch_results_single_node'
        self.batch_results_dir.mkdir(parents=True, exist_ok=True)

        self.cleanup_previous_batches()

    def cleanup_previous_batches(self):
        pattern = str(self.batch_results_dir / 'batch_*.xlsx')
        old_files = glob.glob(pattern)
        pattern_csv = str(self.batch_results_dir / 'batch_*.csv')
        old_files.extend(glob.glob(pattern_csv))

        for file in old_files:
            try:
                os.remove(file)
                logger.info(f"清理旧批次文件: {file}")
            except Exception as e:
                logger.warning(f"无法删除文件 {file}: {e}")

    def save_batch_results(self, batch_num, records):
        if len(records) == 0:
            logger.warning(f"批次 {batch_num} 没有记录可保存")
            return None

        df_batch = pd.DataFrame(records)
        batch_filename = self.batch_results_dir / f'batch_{batch_num:02d}_single_node.xlsx'

        try:
            if len(df_batch) > 1048576:
                batch_filename = batch_filename.with_suffix('.csv')
                df_batch.to_csv(batch_filename, index=False, encoding='utf-8-sig')
            else:
                df_batch.to_excel(batch_filename, index=False)

            logger.info(f"[SUCCESS] 批次 {batch_num} 结果已保存: {batch_filename}")
            return batch_filename

        except Exception as e:
            logger.error(f"批次 {batch_num} 保存失败: {e}")
            return None

    def get_batch_files(self):
        xlsx_files = list(self.batch_results_dir.glob('batch_*_single_node.xlsx'))
        csv_files = list(self.batch_results_dir.glob('batch_*_single_node.csv'))
        return sorted(xlsx_files + csv_files)

    def merge_all_batches(self):
        batch_files = self.get_batch_files()

        if len(batch_files) == 0:
            logger.error("没有找到批次结果文件")
            return None

        logger.info(f"开始合并 {len(batch_files)} 个批次文件...")

        all_data = []

        for i, file_path in enumerate(batch_files):
            try:
                logger.info(f"加载批次文件 {i + 1}/{len(batch_files)}: {file_path.name}")

                if file_path.suffix == '.csv':
                    df_batch = pd.read_csv(file_path)
                else:
                    df_batch = pd.read_excel(file_path)

                all_data.append(df_batch)

            except Exception as e:
                logger.error(f"加载批次文件失败 {file_path}: {e}")
                continue

        if not all_data:
            return None

        df_combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"[SUCCESS] 数据合并完成: {len(df_combined):,} 条记录")

        return df_combined


def run_batch_systematic_experiments(batch_num, start_repeat, end_repeat):
    """运行单个批次的系统性异质性组合实验"""

    all_combinations = generate_complete_125_combinations()

    tasks = []
    task_id = 0

    for combo_idx, combination in enumerate(all_combinations):
        for rep in range(start_repeat, end_repeat):
            for directed in directed_opts:
                tasks.append((combination, rep, directed, task_id))
                task_id += 1

    logger.info(f"启动批次 {batch_num} 实验 (重复 {start_repeat}-{end_repeat - 1})")
    logger.info(f"异质性组合: {len(all_combinations)} 种")
    logger.info(f"并行任务: {len(tasks)} 个")

    all_records = []
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=NUM_PROCESSES) as executor:
        future_to_task = {}

        for i in range(0, len(tasks), BATCH_SIZE):
            batch_tasks = tasks[i:i + BATCH_SIZE]
            for task in batch_tasks:
                future = executor.submit(process_single_experiment_single_node, task)
                future_to_task[future] = task

        with tqdm(total=len(tasks), desc=f"批次{batch_num}", unit="task") as pbar:
            for future in as_completed(future_to_task):
                try:
                    records = future.result(timeout=300)
                    all_records.extend(records)
                    pbar.update(1)
                except Exception as e:
                    pbar.update(1)
                    logger.error(f"任务失败: {e}")

    batch_time = time.time() - start_time
    logger.info(f"批次 {batch_num} 完成! 用时: {batch_time:.1f}s")

    gc.collect()
    return all_records


def main_gmm_single_node_experiments():
    """主函数:运行GMM网络单节点攻击分析批次实验"""

    logger.info("启动GMM网络单节点攻击分析实验")
    logger.info(f"网络生成策略: GMM网络生成器")
    logger.info(f"攻击分析策略: 每次移除1个节点")
    logger.info(f"⭐ DomiRank策略: 从3N维向量直接排序,不取平均")
    logger.info(f"固定alpha值: {FIXED_ALPHA}")
    logger.info(f"中心性指标: DomiRank, Degree, PageRank, Betweenness, Closeness, CI, Eigenvector, WeightedDegree")
    logger.info(f"总重复次数: {total_repeats}")
    logger.info(f"总批次数: {total_batches}")

    batch_manager = BatchManager()

    overall_start_time = time.time()
    successful_batches = 0

    for batch_num in range(1, total_batches + 1):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"开始批次 {batch_num}/{total_batches}")
        logger.info(f"{'=' * 60}")

        start_repeat = (batch_num - 1) * n_repeats_per_batch
        end_repeat = batch_num * n_repeats_per_batch

        try:
            records = run_batch_systematic_experiments(batch_num, start_repeat, end_repeat)

            if records:
                batch_file = batch_manager.save_batch_results(batch_num, records)
                if batch_file:
                    successful_batches += 1

            del records
            gc.collect()

        except Exception as e:
            logger.error(f"批次 {batch_num} 运行失败: {e}")
            continue

    total_time = time.time() - overall_start_time

    logger.info(f"\n{'=' * 60}")
    logger.info(f"所有批次实验完成!")
    logger.info(f"总用时: {total_time / 60:.1f} 分钟")
    logger.info(f"成功批次: {successful_batches}/{total_batches}")

    # 合并结果
    df_combined = batch_manager.merge_all_batches()

    if df_combined is not None:
        try:
            final_filename = 'D:/traderank/钴产业链/gmm_attack_single_node_complete2.xlsx'
            if len(df_combined) > 1048576:
                final_filename = final_filename.replace('.xlsx', '.csv')
                df_combined.to_csv(final_filename, index=False, encoding='utf-8-sig')
            else:
                df_combined.to_excel(final_filename, index=False)

            logger.info(f"[SUCCESS] 最终结果已保存: {final_filename}")

            # 统计报告
            logger.info(f"\n最终统计报告:")
            logger.info(f"  • 总记录数: {len(df_combined):,}")
            logger.info(f"  • 总用时: {total_time / 60:.1f} 分钟")

            centrality_performance = df_combined.groupby('中心性指标')['AUDC'].agg(['mean', 'std']).round(6)
            logger.info(f"\n各中心性指标攻击效果:")
            for metric in centrality_performance.index:
                mean_audc = centrality_performance.loc[metric, 'mean']
                std_audc = centrality_performance.loc[metric, 'std']
                logger.info(f"  • {metric}: {mean_audc:.6f} ± {std_audc:.6f}")

        except Exception as e:
            logger.error(f"最终结果保存失败: {e}")

    return df_combined


if __name__ == "__main__":
    logger.info("启动GMM网络DomiRank单节点攻击分析实验")
    logger.info("主要特点:")
    logger.info("  1. 固定alpha=0.01")
    logger.info("  2. 每次移除1个节点(类似代码2的stepWithoutReward)")
    logger.info("  3. 基于节点度数计算累积成本")
    logger.info("  4. 输出cost和MaxCCList文件用于绘图(类似代码3)")
    logger.info("  5. 使用GMM网络生成器")
    logger.info("  6. 新增CI、特征向量、加权度中心性,移除Katz中心性")
    logger.info("  7. ⭐ DomiRank从3N维向量直接排序,不取平均")

    start_time = time.time()

    try:
        result = main_gmm_single_node_experiments()

        if result is not None:
            logger.info("[COMPLETE] 实验成功完成!")
            total_time = time.time() - start_time
            logger.info(f"程序总运行时间: {total_time / 3600:.1f} 小时")

    except Exception as e:
        logger.error(f"程序异常: {e}")
        logger.error(traceback.format_exc())
    finally:
        logger.info("程序结束")