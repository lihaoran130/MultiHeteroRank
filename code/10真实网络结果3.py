import numpy as np
import time
import os
import pandas as pd
import random
import argparse
import networkx as nx
from scipy import sparse
import sys
import logging
import traceback
import warnings
from collections import defaultdict

# 导入domirank模块
try:
    sys.path.append('E:/网络/python/traderank/单进程domirank/')
    import domirank as dr
except ImportError:
    print("警告: domirank模块未找到，MultiLayer DomiRank将不可用")
    dr = None

warnings.filterwarnings('ignore')

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========================================================================
# 真实网络数据配置
# ========================================================================

REAL_NETWORK_CONFIGS = {
    'fao_trade_multiplex': {
        'nodes': 214,
        'layers': (1, 2),
        'description': '联合国粮农组织贸易网络'
    },
    'celegans_connectome_multiplex': {
        'nodes': 279,
        'layers': (2, 3),
        'description': '秀丽隐杆线虫神经连接网络'
    },
    'Brain': {
        'nodes': 242,
        'layers': (1, 2),
        'description': '脑网络连接组'
    },
    'Krackhardt-High-Tech_multiplex': {
        'nodes': 21,
        'layers': (2, 3),
        'description': '克拉克哈特高科技公司组织网络'
    },
    'london_transport_multiplex': {
        'nodes': 369,
        'layers': (2, 3),
        'description': '伦敦公共交通多层网络'
    },
    'Phys': {
        'nodes': 246,
        'layers': (2, 3),
        'description': '物理学家合作网络(多层)'
    },
    'fb-tw': {
        'nodes': 1043,
        'layers': (1, 2),
        'description': 'Facebook-Twitter社交网络'
    },
    'netsci_co-authorship_multiplex': {
        'nodes': 1400,
        'layers': (1, 2),
        'description': '网络科学合作者网络'
    },
    'sacchpomb_genetic_multiplex': {
        'nodes': 4092,
        'layers': (4, 6),
        'description': '酵母基因相互作用网络'
    },
    'homo_genetic_multiplex': {
        'nodes': 18222,
        'layers': (1, 2),
        'description': '人类基因相互作用网络'
    },
    'Sanremo2016_final_multiplex': {
        'nodes': 56562,
        'layers': (1, 2),
        'description': '2016圣雷莫音乐节社交网络'
    },
    'AirTrain': {
        'nodes': 84,
        'layers': (1, 2),
        'description': '航空列车运输网络'
    },
    'EUAirTransportation_multiplex': {
        'nodes': 450,
        'layers': (1, 2),
        'description': '欧盟航空运输网络'
    },
}


def get_network_info(network_name):
    """获取网络信息"""
    if network_name in REAL_NETWORK_CONFIGS:
        config = REAL_NETWORK_CONFIGS[network_name]
        return config['nodes'], config['layers'], config['description']
    else:
        logger.warning(f"未知网络: {network_name}")
        return None, None, None


def list_available_networks():
    """列出所有可用的网络及其信息"""
    logger.info("\n" + "=" * 80)
    logger.info("可用的真实网络数据集:")
    logger.info("=" * 80)

    categories = {
        '小规模网络 (< 300节点)': [],
        '中等规模网络 (300-1500节点)': [],
        '大规模网络 (> 1500节点)': []
    }

    for name, config in REAL_NETWORK_CONFIGS.items():
        nodes = config['nodes']
        if nodes < 300:
            categories['小规模网络 (< 300节点)'].append((name, config))
        elif nodes < 1500:
            categories['中等规模网络 (300-1500节点)'].append((name, config))
        else:
            categories['大规模网络 (> 1500节点)'].append((name, config))

    for category, networks in categories.items():
        if networks:
            logger.info(f"\n{category}:")
            for name, config in sorted(networks, key=lambda x: x[1]['nodes']):
                logger.info(f"  - {name}")
                logger.info(f"    节点数: {config['nodes']}, "
                            f"层: {config['layers']}, "
                            f"说明: {config['description']}")


def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ========================================================================
# MCC计算函数
# ========================================================================

def find_connected_components(graph):
    """找到图的所有连通分量"""
    connected_components = [set(component) for component in nx.connected_components(graph)]
    index_map = {}
    for i, component in enumerate(connected_components):
        for node in component:
            index_map[node] = i
    return connected_components, index_map


def deledge(graph, index_map, remove_edge):
    """删除不在同一连通分量中的边"""
    edges_to_remove = []
    for (u, v) in list(graph.edges()):
        if u in index_map and v in index_map and index_map[u] == index_map[v]:
            continue
        else:
            edges_to_remove.append((u, v))
            remove_edge.add((u, v))
            remove_edge.add((v, u))
    graph.remove_edges_from(edges_to_remove)


def MCC(G1, G2, remove_edge):
    """计算2层网络的多层连通分量"""
    connected_components1, index_map1 = find_connected_components(G1)
    connected_components2, index_map2 = find_connected_components(G2)

    iteration = 0
    max_iterations = 1000

    while connected_components1 != connected_components2 and iteration < max_iterations:
        deledge(G2, index_map1, remove_edge[1])
        connected_components2, index_map2 = find_connected_components(G2)

        deledge(G1, index_map2, remove_edge[0])
        connected_components1, index_map1 = find_connected_components(G1)

        iteration += 1

    if iteration >= max_iterations:
        logger.warning(f"MCC达到最大迭代次数: {max_iterations}")

    return connected_components1


def find_max_set_length(set_list):
    """返回集合列表中最大集合的长度"""
    return len(max(set_list, key=len, default=set()))


# ========================================================================
# 网络加载函数
# ========================================================================

def read_multiplex(path, N):
    """读取多层网络数据"""
    graphs = []
    g = nx.Graph()
    for i in range(N):
        g.add_node(i)

    with open(path, "r") as lines:
        cur_id = 1
        for l in lines:
            elems = l.strip().split()
            if len(elems) < 3:
                continue

            layer_id = int(elems[0])

            if cur_id != layer_id:
                graphs.append(g)
                g = nx.Graph()
                for i in range(N):
                    g.add_node(i)
                cur_id = layer_id

            node_id_1 = int(elems[1]) - 1
            node_id_2 = int(elems[2]) - 1

            if node_id_1 == node_id_2:
                continue

            weight = float(elems[3]) if len(elems) > 3 else 1.0
            g.add_edge(node_id_1, node_id_2, weight=weight)

    graphs.append(g)
    return graphs


# ========================================================================
# 中心性计算函数
# ========================================================================

def nx_to_sparse_matrix(G, nodelist=None, weight='weight'):
    """将NetworkX图转换为scipy稀疏矩阵"""
    try:
        sparse_adj = nx.to_scipy_sparse_array(G, nodelist=nodelist, weight=weight,
                                              dtype=np.float64, format='csr')
        return sparse_adj
    except Exception as e:
        logger.warning(f"稀疏矩阵转换失败: {e}")
        if nodelist is None:
            nodelist = list(G.nodes())
        n = len(nodelist)
        node_to_idx = {node: i for i, node in enumerate(nodelist)}
        rows, cols, data = [], [], []
        for u, v, d in G.edges(data=True):
            if u in node_to_idx and v in node_to_idx:
                i, j = node_to_idx[u], node_to_idx[v]
                w = d.get(weight, 1.0)
                rows.append(i)
                cols.append(j)
                data.append(w)
        return sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)


def calculate_collective_influence_v2(G, l=2):
    """计算集体影响力"""
    ci_values = {}
    try:
        G_undirected = G.to_undirected() if G.is_directed() else G

        for node in G.nodes():
            if not G_undirected.has_node(node):
                ci_values[node] = 0.0
                continue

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


def merge_two_layers(G1, G2):
    """合并两层网络为单层网络（边权重相加）"""
    try:
        all_nodes = set(G1.nodes()) | set(G2.nodes())
        merged_graph = nx.Graph()
        merged_graph.add_nodes_from(all_nodes)

        edge_weights = {}
        for G in [G1, G2]:
            for u, v, data in G.edges(data=True):
                edge = (u, v) if u < v else (v, u)
                weight = data.get('weight', 1.0)
                edge_weights[edge] = edge_weights.get(edge, 0) + weight

        for (u, v), total_weight in edge_weights.items():
            merged_graph.add_edge(u, v, weight=total_weight)

        return merged_graph
    except Exception as e:
        logger.error(f"网络合并失败: {e}")
        return nx.Graph()


def ensure_complete_centrality(centrality_dict, all_nodes, default_value=0.0):
    """确保中心性字典包含所有节点"""
    complete_dict = {}
    for node in all_nodes:
        if node in centrality_dict:
            complete_dict[node] = centrality_dict[node]
        else:
            complete_dict[node] = default_value
    return complete_dict


def compute_all_centralities(G1, G2, omega_val=1, original_nodes=None):
    """
    计算所有8种中心性指标
    ⭐ DomiRank采用2N维向量直接排序,不求平均
    """
    try:
        if original_nodes is None:
            original_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

        num_nodes = len(original_nodes)
        centrality_results = {}

        node_mapping = {original_id: new_id for new_id, original_id in enumerate(original_nodes)}
        reverse_mapping = {new_id: original_id for original_id, new_id in node_mapping.items()}

        G1_remapped = nx.relabel_nodes(G1, node_mapping)
        G2_remapped = nx.relabel_nodes(G2, node_mapping)

        merged_graph = merge_two_layers(G1_remapped, G2_remapped)

        logger.info("开始计算各种中心性指标...")

        # 1. MultiLayer DomiRank - ⭐ 保存完整的2N维向量用于后续排序
        if dr is not None:
            try:
                logger.info("  计算 MultiLayer DomiRank...")
                nodelist_sequential = list(range(num_nodes))
                sparse_adj1 = nx_to_sparse_matrix(G1_remapped, nodelist=nodelist_sequential, weight='weight')
                sparse_adj2 = nx_to_sparse_matrix(G2_remapped, nodelist=nodelist_sequential, weight='weight')
                adjacency_matrices = [sparse_adj1, sparse_adj2]

                success, multilayer_centrality = dr.multilayer_domirank_simplified(
                    adjacency_matrices, omega_12=omega_val, omega_23=0, omega_13=0, analytical=True
                )

                if success:
                    # ⭐ 保存完整的2N维向量和映射信息
                    centrality_results['multilayer_domirank_vector'] = multilayer_centrality
                    centrality_results['multilayer_domirank_reverse_mapping'] = reverse_mapping
                    centrality_results['multilayer_domirank_num_nodes'] = num_nodes

                    # 为兼容性创建一个dummy字典(实际排序时不使用)
                    centrality_results['multilayer_domirank'] = {i: 0.0 for i in range(num_nodes)}

                    logger.info(f"    ✓ DomiRank计算成功,保存2N={len(multilayer_centrality)}维向量")
                else:
                    centrality_results['multilayer_domirank'] = {i: 0.0 for i in range(num_nodes)}
            except Exception as e:
                logger.error(f"DomiRank计算失败: {e}")
                centrality_results['multilayer_domirank'] = {i: 0.0 for i in range(num_nodes)}
        else:
            logger.warning("DomiRank模块未加载，跳过MultiLayer DomiRank")
            centrality_results['multilayer_domirank'] = {i: 0.0 for i in range(num_nodes)}

        # 2. Degree Centrality（合并网络）
        try:
            logger.info("  计算 Degree Centrality...")
            dc = nx.degree_centrality(merged_graph)
            centrality_results['degree_centrality'] = ensure_complete_centrality(
                dc, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"度中心性失败: {e}")
            centrality_results['degree_centrality'] = {i: 0.0 for i in range(num_nodes)}

        # 3. Weighted Degree Centrality（合并网络）
        try:
            logger.info("  计算 Weighted Degree Centrality...")
            weighted_degree_cent = {}
            for node in range(num_nodes):
                if merged_graph.has_node(node):
                    weighted_degree = sum(
                        data.get('weight', 1.0)
                        for _, _, data in merged_graph.edges(node, data=True)
                    )
                    weighted_degree_cent[node] = weighted_degree
                else:
                    weighted_degree_cent[node] = 0.0

            max_wd = max(weighted_degree_cent.values()) if weighted_degree_cent else 1
            if max_wd > 0:
                weighted_degree_cent = {k: v / max_wd for k, v in weighted_degree_cent.items()}

            centrality_results['weighted_degree_centrality'] = weighted_degree_cent
        except Exception as e:
            logger.error(f"加权度中心性失败: {e}")
            centrality_results['weighted_degree_centrality'] = {i: 0.0 for i in range(num_nodes)}

        # 4. PageRank（合并网络）
        try:
            logger.info("  计算 PageRank...")
            pr = nx.pagerank(merged_graph, weight='weight', max_iter=100)
            centrality_results['pagerank'] = ensure_complete_centrality(
                pr, range(num_nodes), default_value=1.0 / num_nodes
            )
        except Exception as e:
            logger.error(f"PageRank失败: {e}")
            centrality_results['pagerank'] = {i: 1.0 / num_nodes for i in range(num_nodes)}

        # 5. Betweenness Centrality（合并网络）
        try:
            logger.info("  计算 Betweenness Centrality...")
            if num_nodes > 5000:
                k_sample = min(500, num_nodes // 10)
                bc = nx.betweenness_centrality(merged_graph, k=k_sample, weight='weight')
            else:
                bc = nx.betweenness_centrality(merged_graph, weight='weight')

            centrality_results['betweenness'] = ensure_complete_centrality(
                bc, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"中介中心性失败: {e}")
            centrality_results['betweenness'] = {i: 0.0 for i in range(num_nodes)}

        # 6. Closeness Centrality（合并网络）
        try:
            logger.info("  计算 Closeness Centrality...")
            if num_nodes > 5000:
                centrality_results['closeness'] = {i: 0.0 for i in range(num_nodes)}
            else:
                cc_dict = {}
                G_undirected = merged_graph.to_undirected()
                for component in nx.connected_components(G_undirected):
                    if len(component) > 1:
                        subgraph = G_undirected.subgraph(component)
                        cc_component = nx.closeness_centrality(subgraph)
                        cc_dict.update(cc_component)
                    else:
                        for node in component:
                            cc_dict[node] = 0.0

                centrality_results['closeness'] = ensure_complete_centrality(
                    cc_dict, range(num_nodes), default_value=0.0
                )
        except Exception as e:
            logger.error(f"接近中心性失败: {e}")
            centrality_results['closeness'] = {i: 0.0 for i in range(num_nodes)}

        # 7. Eigenvector Centrality（合并网络）
        try:
            logger.info("  计算 Eigenvector Centrality...")
            try:
                ec = nx.eigenvector_centrality(
                    merged_graph, weight='weight', max_iter=1000, tol=1e-4
                )
            except nx.PowerIterationFailedConvergence as e:
                logger.warning(f"特征向量中心性未完全收敛")
                ec = e.args[1] if len(e.args) > 1 else {}

            centrality_results['eigenvector_centrality'] = ensure_complete_centrality(
                ec, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"特征向量中心性失败: {e}")
            centrality_results['eigenvector_centrality'] = {i: 0.0 for i in range(num_nodes)}

        # 8. Collective Influence（合并网络）
        try:
            logger.info("  计算 Collective Influence...")
            ci = calculate_collective_influence_v2(merged_graph, l=2)
            centrality_results['collective_influence'] = ensure_complete_centrality(
                ci, range(num_nodes), default_value=0.0
            )
        except Exception as e:
            logger.error(f"集体影响力失败: {e}")
            centrality_results['collective_influence'] = {i: 0.0 for i in range(num_nodes)}

        # 反向映射到原始节点ID (除了DomiRank的2N维向量)
        centrality_results_original = {}
        for metric, values_remapped in centrality_results.items():
            # ⭐ 保留DomiRank的特殊字段
            if metric in ['multilayer_domirank_vector', 'multilayer_domirank_reverse_mapping',
                          'multilayer_domirank_num_nodes']:
                centrality_results_original[metric] = values_remapped
            else:
                centrality_results_original[metric] = {}
                for remapped_id in range(num_nodes):
                    if remapped_id in reverse_mapping:
                        original_id = reverse_mapping[remapped_id]
                        centrality_results_original[metric][original_id] = values_remapped.get(remapped_id, 0.0)

        logger.info("所有中心性指标计算完成!")
        return centrality_results_original

    except Exception as e:
        logger.error(f"中心性计算失败: {e}\n{traceback.format_exc()}")
        return {}


# ========================================================================
# ⭐ 从2N维向量创建解决方案
# ========================================================================

def create_solution_from_domirank_vector(multilayer_centrality, reverse_mapping, num_nodes):
    """
    ⭐ 从2N维DomiRank向量直接创建排序解决方案
    """
    position_data = []

    for idx in range(len(multilayer_centrality)):
        centrality_value = multilayer_centrality[idx]

        if idx < num_nodes:
            original_node_id = reverse_mapping[idx]
            layer = 1
        else:
            original_node_id = reverse_mapping[idx - num_nodes]
            layer = 2

        position_data.append({
            'position': idx,
            'centrality': centrality_value,
            'node_id': original_node_id,
            'layer': layer
        })

    # 按中心性值降序排序
    position_data.sort(key=lambda x: (-x['centrality'], x['position']))

    # 提取排序后的节点序列
    solution = []
    seen_nodes = set()

    for data in position_data:
        node_id = data['node_id']
        if node_id not in seen_nodes:
            solution.append(node_id)
            seen_nodes.add(node_id)

    logger.info(f"    从2N维向量生成解决方案: {len(solution)}个唯一节点")

    return solution


# ========================================================================
# 权重计算函数
# ========================================================================

def calculate_node_weights(G1, G2):
    """计算每个节点的权重（基于度归一化）"""
    weights = [{}, {}]

    degree1 = dict(G1.degree())
    maxDegree1 = max(degree1.values()) if degree1 else 1

    degree2 = dict(G2.degree())
    maxDegree2 = max(degree2.values()) if degree2 else 1

    all_nodes = set(G1.nodes()) | set(G2.nodes())

    for node in all_nodes:
        weights[0][node] = degree1.get(node, 0) / maxDegree1
        weights[1][node] = degree2.get(node, 0) / maxDegree2

    return weights


# ========================================================================
# 主要计算函数
# ========================================================================

def GetSolution_with_centralities(data_test, save_dir, stepRatio, num_nodes, layers):
    """
    使用8种中心性方法进行网络dismantling
    ⭐ DomiRank使用2N维向量直接排序
    """
    random.seed(0)
    test_name = data_test.split('/')[-1].replace('.edges', '')
    save_dir_local = save_dir + '/StepRatio_%.4f' % stepRatio
    mkdir(save_dir_local)

    logger.info(f"读取网络: {data_test}")
    graphs = read_multiplex(data_test, num_nodes)

    if len(graphs) < max(layers):
        logger.error(f"网络层数不足: 需要至少{max(layers)}层，实际{len(graphs)}层")
        return []

    G1 = graphs[layers[0] - 1]
    G2 = graphs[layers[1] - 1]

    logger.info(f"Layer {layers[0]}: {G1.number_of_nodes()} 节点, {G1.number_of_edges()} 边")
    logger.info(f"Layer {layers[1]}: {G2.number_of_nodes()} 节点, {G2.number_of_edges()} 边")

    all_nodes = sorted(set(G1.nodes()) | set(G2.nodes()))

    # 计算初始MCC
    remove_edge = [set(), set()]
    G1_copy = G1.copy()
    G2_copy = G2.copy()
    connected_components = MCC(G1_copy, G2_copy, remove_edge)
    initial_mcc = find_max_set_length(connected_components)
    logger.info(f"初始MCC: {initial_mcc}")

    weights = calculate_node_weights(G1, G2)
    total_weight0 = sum(weights[0].values())
    total_weight1 = sum(weights[1].values())

    logger.info(f"\n{'=' * 60}")
    logger.info(f"网络: {test_name}, 节点数: {len(all_nodes)}")
    logger.info(f"{'=' * 60}")

    centralities = compute_all_centralities(G1, G2, omega_val=0.5, original_nodes=all_nodes)

    centrality_methods = [
        'multilayer_domirank',
        'degree_centrality',
        'weighted_degree_centrality',
        'pagerank',
        'betweenness',
        'closeness',
        'eigenvector_centrality',
        'collective_influence'
    ]

    results_summary = []

    for method_name in centrality_methods:
        if method_name not in centralities:
            logger.warning(f"跳过未计算的方法: {method_name}")
            continue

        logger.info(f"\n开始测试方法: {method_name}")

        try:
            # ⭐ 特殊处理DomiRank: 使用2N维向量直接排序
            if method_name == 'multilayer_domirank' and 'multilayer_domirank_vector' in centralities:
                multilayer_centrality = centralities['multilayer_domirank_vector']
                reverse_mapping = centralities['multilayer_domirank_reverse_mapping']
                num_nodes_dr = centralities['multilayer_domirank_num_nodes']

                logger.info(f"  使用2N维向量直接排序 (向量长度: {len(multilayer_centrality)})")
                solution = create_solution_from_domirank_vector(
                    multilayer_centrality, reverse_mapping, num_nodes_dr
                )
            else:
                # 其他方法: 传统的字典排序
                centrality_dict = centralities[method_name]
                sorted_nodes = sorted(centrality_dict.items(), key=lambda x: (-x[1], x[0]))
                solution = [node for node, _ in sorted_nodes]

            result_file1 = f'{save_dir_local}/Solution_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'
            result_file2 = f'{save_dir_local}/NormalizedLMCC_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'
            result_file3 = f'{save_dir_local}/Cost_{test_name}_{method_name}_{layers[0]}{layers[1]}.txt'

            with open(result_file1, 'w') as f_out:
                for node in solution:
                    f_out.write(f'{node}\n')

            MaxCCList = [1.0]
            cost_list = [0.0]
            total_cost = 0.0

            G1_work = G1.copy()
            G2_work = G2.copy()
            covered_set = set()

            for idx, node in enumerate(solution):
                covered_set.add(node)
                if G1_work.has_node(node):
                    G1_work.remove_node(node)
                if G2_work.has_node(node):
                    G2_work.remove_node(node)

                remove_edge_temp = [set(), set()]
                G1_temp = G1_work.copy()
                G2_temp = G2_work.copy()
                connected_components = MCC(G1_temp, G2_temp, remove_edge_temp)
                current_mcc = find_max_set_length(connected_components)
                normalized_mcc = current_mcc / initial_mcc if initial_mcc > 0 else 0
                MaxCCList.append(normalized_mcc)

                node_cost = (weights[0].get(node, 0) / total_weight0 +
                             weights[1].get(node, 0) / total_weight1) / 2.0
                total_cost += node_cost
                cost_list.append(total_cost)

                if (idx + 1) % 500 == 0 or idx < 10:
                    logger.info(f"  进度: {idx + 1}/{len(solution)}, "
                                f"节点: {node}, "
                                f"LMCC={normalized_mcc:.4f}, "
                                f"Cost={total_cost:.4f}")

                if current_mcc <= 1:
                    logger.info(f"  网络已完全破碎，提前结束于第{idx + 1}步")
                    remaining_nodes = solution[idx + 1:]
                    for rem_node in remaining_nodes:
                        MaxCCList.append(1 / initial_mcc if initial_mcc > 0 else 0)
                        rem_cost = (weights[0].get(rem_node, 0) / total_weight0 +
                                    weights[1].get(rem_node, 0) / total_weight1) / 2.0
                        total_cost += rem_cost
                        cost_list.append(total_cost)
                    break

            with open(result_file2, 'w') as f_out:
                for lmcc in MaxCCList:
                    f_out.write(f'{lmcc:.8f}\n')

            with open(result_file3, 'w') as f_out:
                for cost in cost_list:
                    f_out.write(f'{cost:.8f}\n')

            if len(MaxCCList) > 1 and len(cost_list) >= len(MaxCCList):
                audc = np.trapz(MaxCCList, cost_list[:len(MaxCCList)])
            else:
                audc = 0.0

            results_summary.append({
                'method': method_name,
                'audc': audc,
                'final_cost': total_cost,
                'final_mcc': MaxCCList[-1] if MaxCCList else 0
            })

            logger.info(f"  方法 {method_name} 完成: AUDC={audc:.6f}, 最终Cost={total_cost:.4f}")

        except Exception as e:
            logger.error(f"  方法 {method_name} 失败: {e}")
            logger.error(traceback.format_exc())

    if results_summary:
        df = pd.DataFrame(results_summary)
        summary_file = f'{save_dir_local}/summary_{test_name}_{layers[0]}{layers[1]}.csv'
        df.to_csv(summary_file, index=False)
        logger.info(f"\n结果摘要已保存: {summary_file}")
        logger.info("\n各方法AUDC对比:")
        for _, row in df.iterrows():
            logger.info(f"  {row['method']}: {row['audc']:.6f}")

    return results_summary


def main():
    ap = argparse.ArgumentParser(description='真实网络多层网络拆解实验')
    ap.add_argument("-o", "--output",
                    default="E:/traderank/钴产业链/结果3/真实网络/homo_test/",
                    help="输出路径")
    ap.add_argument("-n", "--networks",
                    nargs='+',
                    help="要测试的网络名称列表")
    ap.add_argument("-l", "--list",
                    action='store_true',
                    help="列出所有可用的网络")
    args = vars(ap.parse_args())

    if args['list']:
        list_available_networks()
        return

    data_test_path = "E:/traderank/Multi-network/多层网络数据集/multiplex_edges/"

    if args['networks']:
        test_networks = args['networks']
        data_test_name = []
        date_test_n = []
        data_test_layer = []

        for net_name in test_networks:
            if net_name in REAL_NETWORK_CONFIGS:
                config = REAL_NETWORK_CONFIGS[net_name]
                data_test_name.append(net_name)
                date_test_n.append(config['nodes'])
                data_test_layer.append(config['layers'])
            else:
                logger.warning(f"未知网络: {net_name}，跳过")
    else:
        data_test_name = [
            'fao_trade_multiplex',
            # 'celegans_connectome_multiplex',
            # 'fb-tw',
            # 'netsci_co-authorship_multiplex',
            # 'sacchpomb_genetic_multiplex',
            # 'homo_genetic_multiplex',
            'EUAirTransportation_multiplex',
            'AirTrain',
            'Krackhardt-High-Tech_multiplex',
            'london_transport_multiplex',
            'Brain',
            'Krackhardt-High-Tech_multiplex',




        ]
        date_test_n = []
        data_test_layer = []

        for net_name in data_test_name:
            config = REAL_NETWORK_CONFIGS[net_name]
            date_test_n.append(config['nodes'])
            data_test_layer.append(config['layers'])

    save_dir = args['output']
    mkdir(save_dir)

    all_results = []
    start_time = time.time()

    logger.info(f"\n{'=' * 80}")
    logger.info(f"开始测试 {len(data_test_name)} 个网络")
    logger.info(f"{'=' * 80}")

    for j in range(len(data_test_name)):
        stepRatio = 0.0
        logger.info(f'\n{"=" * 80}')
        logger.info(f'测试网络: {data_test_name[j]}')
        logger.info(f'节点数: {date_test_n[j]}, 层: {data_test_layer[j]}')
        logger.info(f'{"=" * 80}')

        data_test = data_test_path + data_test_name[j] + '.edges'

        results = GetSolution_with_centralities(
            data_test, save_dir,
            stepRatio, date_test_n[j], data_test_layer[j]
        )

        for result in results:
            result['network'] = data_test_name[j]
            result['nodes'] = date_test_n[j]
            result['layers'] = str(data_test_layer[j])

        all_results.extend(results)

    if all_results:
        df_all = pd.DataFrame(all_results)
        overall_summary = f'{save_dir}/overall_summary.csv'
        df_all.to_csv(overall_summary, index=False)
        logger.info(f"\n总体结果已保存: {overall_summary}")

        logger.info("\n" + "=" * 80)
        logger.info(f"实验完成! 总用时: {(time.time() - start_time) / 60:.2f} 分钟")
        logger.info("=" * 80)
        logger.info("\n各方法AUDC对比 (越小越好):")
        method_avg = df_all.groupby('method')['audc'].mean().sort_values()
        for method, avg_audc in method_avg.items():
            logger.info(f"  {method}: {avg_audc:.6f}")

        logger.info("\n各网络结果:")
        for network in data_test_name:
            network_results = df_all[df_all['network'] == network]
            if not network_results.empty:
                logger.info(f"\n  {network}:")
                for _, row in network_results.iterrows():
                    logger.info(f"    {row['method']}: AUDC={row['audc']:.6f}")


if __name__ == "__main__":
    random.seed(0)
    np.random.seed(0)
    main()